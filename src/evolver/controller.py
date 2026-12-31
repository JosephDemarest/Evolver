"""The evolutionary control loop.

One generation = propose -> build -> TIER-1 public verify -> independent critic -> TIER-2 private
(held-out) re-verify -> archive. Every backend call is gated by the cost policy and recorded in the
two-phase ledger. The deterministic harness is the binding gate; the LLM critic is advisory.

`run_once` runs one generation on one thread. `pool.py` and `worker.py` run many of them concurrently
against the shared store.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from . import personas, roles
from .backends.base import AgentRequest, AgentSpec, Role
from .backends.registry import CONFIG_PRICED_KINDS, Registry
from .config import load_config
from .policy import choose_backend, is_blocked
from .sandbox import run_compare, run_harness
from .stats import decide_gain, decide_improvement, decide_quality, summarize
from .store import Store
from .tasks import get_task

_CODE_FENCE = re.compile(r"```(?:python)?\s*(.*?)```", re.S)


class BackendUnavailable(RuntimeError):
    pass


@dataclass
class GenResult:
    status: str                    # accepted | rejected | blocked | error
    reason: str = ""
    candidate_id: Optional[int] = None
    speedup: Optional[float] = None
    detail: dict | None = None


# ---- per-contract dispatch ----------------------------------------------------------------------
# The handful of things that differ by task.contract, in ONE table instead of `if task.contract ==`
# branches scattered through run_once. Adding an optimization domain = a new row here (+ its roles.*
# functions), not edits to the generation loop.
@dataclass(frozen=True)
class _ContractOps:
    proposer: Callable          # roles.* proposer factory -> (system, prompt)
    builder: Callable           # roles.* builder factory  -> (system, prompt)
    cand_metric_key: str        # compare-result key holding the candidate's per-rep metric
    quality_gated: bool         # lm_generate also gates on token-match (decide_quality)
    uses_gain: bool             # crunch_model uses decide_gain (additive metric); else improvement
    fixer: Callable | None = None   # repair-prompt factory (task, error_text, code) -> (system,
    #                                 prompt); None = the contract has no repair loop
    pitfalls: bool = False          # builder accepts pitfalls= (recent rejection signatures);
    #                                 False keeps the builder call expression byte-identical
    screenable: bool = False        # supports the cheap N-moon correctness pre-screen (crunch)


_CONTRACT_OPS: dict[str, _ContractOps] = {
    "module":       _ContractOps(roles.kb_proposer, roles.kb_builder,
                                 "candidate_durations_ms", quality_gated=False, uses_gain=False),
    "lm_generate":  _ContractOps(roles.lm_proposer, roles.lm_builder,
                                 "candidate_tps", quality_gated=True, uses_gain=False),
    "crunch_model": _ContractOps(roles.crunch_proposer, roles.crunch_builder,
                                 "candidate_corr", quality_gated=False, uses_gain=True,
                                 fixer=roles.crunch_fixer, pitfalls=True, screenable=True),
}
# Default = the function contract: plain proposer/builder, per-rep durations, speed-only.
_DEFAULT_OPS = _ContractOps(roles.proposer, roles.builder, "candidate_durations_ms",
                            quality_gated=False, uses_gain=False)


def _ops_for(contract: str) -> _ContractOps:
    return _CONTRACT_OPS.get(contract, _DEFAULT_OPS)


def _quality_of(cmp: dict, task) -> dict:
    """decide_quality on a compare result — the lm_generate token-match gate (KL advisory)."""
    return decide_quality(cmp["token_match"], cmp["mean_kl"], cmp["max_kl"],
                          min_token_match=task.min_token_match,
                          max_mean_kl=task.max_mean_kl, max_max_kl=task.max_max_kl)


def _decide_tier(ops: _ContractOps, base, cand, task) -> dict:
    """Significance verdict for a tier: paired-gain for an additive metric (crunch_model), else the
    speed/throughput improvement test."""
    if ops.uses_gain:
        return decide_gain(base, cand, min_gain=task.min_corr_gain,
                           tie_sigma_mult=task.tie_sigma_mult)
    return decide_improvement(base, cand, higher_better=task.higher_better)


# Diagnostic keys _score_crunch (their SOLE producer) attaches to a verify result. Copied into
# scores.detail_json on reject so failures are analyzable (Pareto, pitfalls, repair prompts).
# Non-crunch results carry none of them, so their reject detail stays byte-identical.
_DIAG_KEYS = ("candidate_error", "baseline_error", "candidate_diag", "baseline_diag",
              "incorrect_reason", "error_side")


def _diag_detail(cmp: dict) -> dict:
    return {k: cmp[k] for k in _DIAG_KEYS if cmp.get(k) is not None}


class Evolver:
    def __init__(self, project_dir: str | Path = ".", task_id: str = "example_vecops"):
        self.dir = Path(project_dir).resolve()
        self.cfg = load_config(self.dir)
        # Apply the configured sandbox isolation as the process default (an explicit
        # EVOLVER_SANDBOX env var still wins, e.g. tests forcing "subprocess").
        iso = (self.cfg.get("sandbox", {}) or {}).get("isolation")
        if iso:
            os.environ.setdefault("EVOLVER_SANDBOX", str(iso).strip().lower())
        self.store = Store(self.dir / "evolver.db")
        self._reconcile_stuck_candidates()
        self._reap_stale_reservations()
        self.registry = Registry(self.cfg.get("backends", {}))
        self._warn_zero_price_backends()
        self.task = get_task(task_id)
        self.runs = self.dir / "runs"
        self.workspace = self.dir / "workspace" / "target"
        # backends with a token bucket — only these pay the rate-limit check. Map name ->
        # (tpm, rpm) so _call can thread the CONFIGURED caps into rate_try, which lazily seeds a
        # missing bucket (a configured backend is paced even if its bucket was never pre-created).
        self._rate_backends: dict[str, tuple[int | None, int | None]] = {
            n: ((c or {}).get("tpm"), (c or {}).get("rpm"))
            for n, c in self.cfg.get("backends", {}).items()
            if (c or {}).get("tpm") or (c or {}).get("rpm")}
        self._agent: Optional[str] = None  # current agent identity (set per generation)
        sw = self.cfg.get("swarm", {}) or {}
        self._cross_check = bool(sw.get("cross_check"))
        # >0 lets a contract-declared fixer make ONE repair attempt on a repairable tier-1
        # failure before the reject stands (values >1 reserved; still one attempt today).
        self._repair_attempts = max(0, int(sw.get("repair_attempts", 0) or 0))
        # inject recent rejection signatures into pitfalls-aware builders (crunch): read-only,
        # prompt-only, renders empty until rejection data exists.
        self._pitfalls = bool(sw.get("pitfalls", True))
        # advisory-critic routing: "on" (default, current behavior) | "free" (route to a zero-cost
        # backend, else skip) | "off" (skip entirely). The critic is non-binding, so skipping it
        # never changes an accept/reject — the deterministic harness is the gate.
        self._critic = str(sw.get("critic", "on")).strip().lower()
        # cheap correctness pre-screen: run a candidate on the first N moons before the full paired
        # compare so broken/defective candidates die cheap (crunch-only; 0 = off).
        self._screen_moons = max(0, int(sw.get("screen_moons", 0) or 0))

    def _reconcile_stuck_candidates(self) -> None:
        """Run the startup insurance sweep (Store.reconcile_stuck_built) on every process start.

        Best-effort: a brand-new project dir has no schema yet (init_project() hasn't run), so the
        underlying SELECT against `candidates` fails with "no such table" — that is not a reconcile
        failure, just nothing to reconcile yet, so it's swallowed rather than raised (mirrors the
        existing best-effort table-may-be-absent pattern used by Store.register_host /
        list_host_status for the same "older/uninitialized DB" reason). A genuine reconcile bug must
        not block every `evolver` invocation from starting.
        """
        max_age_s = _env_float("EVOLVER_RECONCILE_MAX_AGE_S", 3600.0)
        try:
            self.store.reconcile_stuck_built(max_age_s=max_age_s)
        except Exception:
            pass

    def _reap_stale_reservations(self) -> None:
        """Run the startup insurance sweep (Store.reap_stale_reservations) on every process start.

        Same rationale and same defensive shape as _reconcile_stuck_candidates just above: a
        stranded 'reserved' ledger row permanently shrinks the effective budget until reclaimed (see
        Store.reap_stale_reservations' docstring), and the sweep needs to run even on a process that
        never gets to a clean shutdown. Best-effort for the identical reason too — a brand-new
        project dir has no schema yet (init_project() hasn't run), so the underlying SELECT against
        `ledger` fails with "no such table"; that's nothing to reap yet, not a reap failure, so it's
        swallowed rather than raised. A genuine reap bug must not block every `evolver` invocation.
        """
        max_age_s = _env_float("EVOLVER_RESERVATION_REAP_S", 1800.0)
        try:
            self.store.reap_stale_reservations(max_age_s=max_age_s)
        except Exception:
            pass

    def _warn_zero_price_backends(self) -> None:
        """Catch the evolver.toml-hand-edit path that bypasses `evolver backend enable` entirely.

        `backend_enable` (cli.py) refuses to enable a config-driven-kind backend (openai_compat/
        azure/anthropic) with an unset-or-zero price, since cost_usd = (tokens/1000) * usd_per_1k_*
        always computes to 0.0 in that case, so backend_state.spent_usd never rises and
        cap_usd/global_cap_usd enforcement never trips regardless of real spend. But a user can
        also add a backend straight into evolver.toml with `enabled = true` and never touch the
        CLI at all -- that path needs the same visibility. Unlike the CLI, we WARN rather than
        refuse: this runs on every `Evolver()` construction (including a fresh `evolver init`,
        before init_project() has created any schema), and raising here could abort a legitimate
        run over what might be a deliberately-free custom backend the user just didn't think to
        price. Best-effort like _reconcile_stuck_candidates: a missing `blackboard` table (schema
        not created yet) must not block startup.
        """
        for name, cfg in self.cfg.get("backends", {}).items():
            cfg = cfg or {}
            if not cfg.get("enabled") or cfg.get("kind") not in CONFIG_PRICED_KINDS:
                continue
            price_in = float(cfg.get("price_in") or 0.0)
            price_out = float(cfg.get("price_out") or 0.0)
            if price_in <= 0.0 and price_out <= 0.0:
                try:
                    self.store.post(
                        "warning",
                        f"backend '{name}' (kind={cfg.get('kind')}) is enabled with "
                        "price_in/price_out unset-or-zero: cap_usd/global_cap_usd enforcement "
                        "is COMPLETELY INERT for it regardless of real spend -- cost_usd always "
                        "computes to 0.0. Set price_in/price_out in evolver.toml to this "
                        "backend's real $/1k-token rate, or ignore if it is genuinely free.",
                        backend=name)
                except Exception:
                    pass

    # ---- project setup ---------------------------------------------------
    def init_project(self) -> None:
        self.store.init_schema()
        self.store.seed_config(self.cfg.get("globals", {}), self.cfg.get("backends", {}))
        self.runs.mkdir(parents=True, exist_ok=True)
        self.workspace.mkdir(parents=True, exist_ok=True)
        # gen-0 seed candidate
        if self.store.candidate_count(self.task.task_id) == 0:
            # Measure the seed FIRST. A baseline that doesn't run or isn't correct must fail init
            # LOUDLY — never seed a fake 'accepted, verified' champion (a missing measurement used
            # to silently become [1.0]), which would make every real candidate look like a
            # regression and corrupt acceptance for the whole project.
            seed_dir = self.runs / "_seed"
            seed_dir.mkdir(parents=True, exist_ok=True)
            seed_path = seed_dir / "solution.py"
            seed_path.write_text(self.task.seed_solution, encoding="utf-8")
            meas = run_harness(str(seed_path), self.task.task_id, seed=100,
                               reps=self.task.reps_default, mode="both")
            key = {"lm_generate": "tokens_per_sec",
                   "crunch_model": "corr"}.get(self.task.contract, "durations_ms")
            vals = meas.get(key)
            if not meas.get("ok") or not meas.get("correct", True) or not vals:
                raise RuntimeError(
                    f"seed baseline failed for task '{self.task.task_id}' — refusing to seed a "
                    f"broken champion: {meas.get('error') or meas}")
            cid = self.store.add_candidate(
                self.task.task_id, parent_id=None, generation=0,
                code_path="", hypothesis="seed", builder_backend="seed",
                status="accepted")
            code_path = self._write_candidate_code(cid, self.task.seed_solution)
            self.store.conn.execute("UPDATE candidates SET code_path=?, code=? WHERE id=?",
                                    (str(code_path), self.task.seed_solution, cid))
            (self.workspace / "solution.py").write_text(self.task.seed_solution,
                                                        encoding="utf-8")
            stats = summarize(vals)
            unit = _unit(self.task)
            self.store.add_score(
                cid, self.task.primary_metric, stats.mean_ms, unit=unit,
                is_primary=True, higher_better=self.task.higher_better,
                n_iters=stats.n, correctness_ok=True, significant=True,
                validity="valid", verified=True,
                detail={"role": "seed", "stats": stats.as_dict()})
            self.store.post("insight", f"seed baseline: {stats.mean_ms:.3f} {unit}",
                            role="archivist", candidate_id=cid)

    # ---- one generation --------------------------------------------------
    def run_once(self, forced_backend: Optional[str] = None,
                 promote_lock: Optional[str] = None,
                 spec: Optional[AgentSpec] = None,
                 lease_lost: Optional[threading.Event] = None) -> GenResult:
        """Run one generation. `lease_lost` (set by the worker's heartbeat when an authoritative
        renew_lease fails) lets us bail BEFORE accepting/promoting — a peer has re-leased this job
        and is redoing the work, so finishing here would double-commit the candidate. Optional and
        defaulting None so the single-shot `evolver run` caller stays byte-identical."""
        st, task = self.store, self.task
        ops = _ops_for(task.contract)        # per-contract proposer/builder/metric/gates (one table)

        def _lost() -> bool:
            return lease_lost is not None and lease_lost.is_set()

        blocked = is_blocked(st)
        if blocked:
            st.post("warning", f"dispatch blocked: {blocked}")
            return GenResult("blocked", blocked)

        # Per-role backend routing. With no spec (or an unpinned role) this returns
        # `forced_backend`, so the legacy single-backend path is byte-identical. A
        # spec lets proposer/builder/verifier each run on a different backend.
        def backend_for(role: Role) -> Optional[str]:
            if spec and role in spec.role_backends:
                return spec.role_backends[role]
            if spec and spec.default_backend:
                return spec.default_backend
            return forced_backend

        self._agent = spec.name if spec else None

        parent = st.best_candidate(task.task_id)
        if parent is None:
            return GenResult("error", "no seed candidate; run `evolver init` first")
        parent_code = self._materialize_parent(parent)
        gen = int(parent["generation"]) + 1
        built = st.candidate_count(task.task_id, min_generation=1)

        cid: Optional[int] = None   # sentinel: set once the candidate row is inserted below, so the
        # broad except clause knows whether there is a row to mark 'failed' on an uncaught exception.
        try:
            # 1) PROPOSER -------------------------------------------------
            recent = [p["body"] for p in st.recent_posts(
                int(st.get_config("diversity_window", "10") or 10), kinds=("proposal",))]
            wins = _win_lines(st.playbook(task.task_id, 8))     # shared playbook of proven wins
            persona_text = personas.persona_text(spec.persona if spec else None)
            sys_p, prompt_p = ops.proposer(task, f'{parent["primary_value"]:.3f} {_unit(task)}',
                                           recent, persona=persona_text, wins=wins)
            prop = self._call(Role.PROPOSER, prompt_p, sys_p, backend_for(Role.PROPOSER),
                              meta=_stub_hypothesis(task, built))
            if _lost():   # peer re-leased this job mid-work; stop burning tokens (commit already done)
                return GenResult("error", "lease lost; discarding", detail={"lease_lost": True})
            hypothesis = _parse_hypothesis(prop.text)
            st.post("proposal", hypothesis, role="proposer", backend=prop.backend,
                    agent=self._agent)

            # 2) BUILDER (codegen; controller writes the file) ------------
            cur_code = Path(parent_code).read_text(encoding="utf-8") if parent_code else ""
            if ops.pitfalls and self._pitfalls:
                # learned pitfalls: the task's recent failure Pareto, straight into the prompt
                # so the fleet stops re-hitting the same rejection classes.
                pits = [f'{r["signature"]} (x{r["count"]})'
                        for r in st.rejection_signatures(task.task_id)]
                sys_b, prompt_b = ops.builder(task, hypothesis, cur_code, pitfalls=pits)
            else:
                sys_b, prompt_b = ops.builder(task, hypothesis, cur_code)
            # Cycle through the canned variants (not clamp) so concurrent workers,
            # which may read the same `built` count, still explore a mix rather than
            # all landing on the last variant. Real backends diversify per call.
            # No variants (real KernelBench) => stub returns the parent code (a no-op tie).
            stub_solution = (task.stub_variants[built % len(task.stub_variants)]
                             if task.stub_variants else cur_code)
            build = self._call(Role.BUILDER, prompt_b, sys_b, backend_for(Role.BUILDER),
                               meta={"stub_solution": stub_solution})
            if _lost():   # peer re-leased mid-work; abort before archiving a candidate it owns
                return GenResult("error", "lease lost; discarding", detail={"lease_lost": True})
            code = _extract_code(build.text)
            if not code.strip():
                return GenResult("error", "builder produced no code")
            cid = st.add_candidate(task.task_id, parent_id=parent["id"], generation=gen,
                                   code_path="", hypothesis=hypothesis,
                                   proposer_backend=prop.backend,
                                   builder_backend=build.backend, status="built",
                                   agent=(spec.name if spec else None),
                                   persona=(spec.persona if spec else None))
            cand_code = self._write_candidate_code(cid, code)
            st.conn.execute("UPDATE candidates SET code_path=?, code=? WHERE id=?",
                            (str(cand_code), code, cid))

            # 3) TIER-1 verify on a PUBLIC seed — PAIRED in-process timing -----
            pub = 100 + gen
            # 3-screen) CHEAP CORRECTNESS PRE-SCREEN (config-gated, crunch-only) — run the candidate
            # ALONE on the first N moons; if it shows a DEFINITE defect (candidate_error /
            # incorrect_reason), substitute that cheap verdict for the full paired compare so the
            # broken/defective 95% die without training the champion. Only a positive defect signal
            # culls — an infra/ambiguous screen result falls through to the full compare, so the
            # screen can never wrongly drop a valid candidate, and the two-tier gate is untouched.
            scr_cmp = None
            if self._screen_moons > 0 and ops.screenable:
                scr = run_harness(str(cand_code), task.task_id, seed=50000 + gen, reps=1,
                                  mode="both", screen_moons=self._screen_moons)
                if scr.get("candidate_error") is not None or scr.get("incorrect_reason") is not None:
                    scr_cmp = scr
            cmp1 = scr_cmp if scr_cmp is not None else run_compare(
                parent_code, str(cand_code), task.task_id, seed=pub, reps=task.reps_default)
            if cmp1.get("error_side") == "baseline":
                # The BASELINE (champion) failed, not the candidate (crunch: _score_crunch is the
                # sole producer of error_side). That is a measurement-infrastructure fault — the
                # candidate was never judged, so it gets NO score row (rejects must stay
                # candidate-fault-only for the pitfalls/Pareto queries). GenResult "error" with
                # the infra marker lets the pool requeue the job for a bounded retry.
                return self._infra_error(cid, cmp1)
            # 3b) ONE-SHOT REPAIR (config-gated, contract-scoped) — a candidate-side crash or
            # defective predictions is usually a small code fault an LLM can fix when shown the
            # error; a tie/infra failure is not repairable. The fixer rewrites runs/<cid>/
            # solution.py and tier-1 re-runs ONCE on the same public seed (the failure classes
            # are deterministic code faults, not draw luck).
            repair_detail: dict = {}
            repairable = (cmp1.get("candidate_error") is not None
                          or cmp1.get("incorrect_reason") is not None)
            if repairable and self._repair_attempts > 0 and ops.fixer is not None:
                rep = self._repair_tier1(ops, cid, cand_code, code, parent_code, pub, cmp1,
                                         backend_for, _lost)
                if rep.get("lease_lost"):   # peer re-leased mid-repair; same bail as post-builder
                    return GenResult("error", "lease lost; discarding", candidate_id=cid,
                                     detail={"lease_lost": True})
                repair_detail = rep["detail"]
                if rep.get("cmp") is not None:
                    cmp1 = rep["cmp"]
                    code = rep["code"]      # later stages (auditor) must see the repaired source
                    if cmp1.get("error_side") == "baseline":   # champion crashed on the RE-run
                        return self._infra_error(cid, cmp1)
            if not cmp1.get("ok", False):
                return self._reject(cid, "broken", f'build/run failed: {cmp1.get("error")}',
                                    value=0.0, detail={**_diag_detail(cmp1), **repair_detail})
            cand_key = ops.cand_metric_key
            if not cmp1.get("correct", False):
                v = summarize(cmp1.get(cand_key) or [0.0]).mean_ms
                # crunch supplies a defect-specific reason; the fallback reproduces the kernel
                # contracts' exact historical text.
                reason = (cmp1.get("incorrect_reason")
                          or f'incorrect (max_abs_err={cmp1.get("max_abs_err")})')
                return self._reject(cid, "incorrect", reason,
                                    value=v, correctness_ok=False,
                                    detail={**_diag_detail(cmp1), **repair_detail})
            b1, c1 = _timing_stats(cmp1, task)
            # quality gate (lm): reject a degraded candidate BEFORE the speed check —
            # a "faster" kernel that changes the model's outputs must never be accepted.
            if ops.quality_gated:
                q1 = _quality_of(cmp1, task)
                if not q1["quality_ok"]:
                    return self._reject(cid, "quality_degraded", q1["reason"],
                                        value=c1.mean_ms, correctness_ok=False,
                                        detail={"tier1_quality": q1})
            dec1 = _decide_tier(ops, b1, c1, task)   # paired-gain (crunch_model) or speed/throughput
            if not dec1["significant"]:
                return self._reject(cid, "tie_or_slower", dec1["reason"],
                                    value=c1.mean_ms, correctness_ok=True,
                                    significant=False,
                                    detail={"tier1": dec1, **repair_detail})

            # 4) independent LLM critic (advisory) ------------------------
            # Routing (self._critic): "off" skips the call; "free" routes it to a zero-cost backend
            # (skips if none); "on" keeps the normal role backend. Advisory only — dissent posts a
            # warning; it never rejects (the harness is binding), so skipping costs no correctness.
            critic_ran_on = None
            if self._critic == "off":
                v_backend = None
            elif self._critic == "free":
                v_backend = self._free_verifier_backend(avoid=build.backend)
            else:
                v_backend = backend_for(Role.VERIFIER)
            if v_backend is not None or self._critic == "on":
                sys_v, prompt_v = roles.verifier(task, True, dec1["reason"])
                crit = self._call(Role.VERIFIER, prompt_v, sys_v, v_backend,
                                  avoid=build.backend, meta={})
                if _lost():   # peer re-leased mid-work; abort before accept/promote
                    return GenResult("error", "lease lost; discarding", candidate_id=cid,
                                     detail={"lease_lost": True})
                critic_ran_on = crit.backend
                st.conn.execute("UPDATE candidates SET verifier_backend=? WHERE id=?",
                                (crit.backend, cid))
                if not _critic_agrees(crit.text):
                    st.post("warning", f"critic dissent on cand {cid}: {crit.text[:120]}",
                            role="verifier", backend=crit.backend, candidate_id=cid,
                            agent=self._agent)

            # 4b) cross-agent integrity audit (optional) — a THIRD backend, independent
            # of both the builder and the first critic, reviews the candidate SOURCE for
            # reward-hacking. Advisory: a flag escalates the held-out re-verify (an extra
            # seed); the deterministic harness stays the binding gate.
            #
            # Skipped only for forced_backend == "stub", whose canned solutions can't reward-hack. Any
            # other forced value names a real backend writing real code, which still needs the audit.
            escalate = False
            if self._cross_check and forced_backend != "stub":
                seen = {build.backend, critic_ran_on} - {None}
                aud_name = choose_backend(self.store, self.registry, Role.VERIFIER, avoid=seen)
                if aud_name and aud_name not in seen:
                    sys_a, prompt_a = roles.auditor(task, code)
                    aud = self._call(Role.VERIFIER, prompt_a, sys_a, aud_name, meta={})
                    if _flagged_reward_hack(aud.text):
                        escalate = True
                        st.post("warning",
                                f"audit flagged cand {cid} for reward-hacking — escalating "
                                f"held-out re-verify ({aud.backend})",
                                role="verifier", backend=aud.backend, candidate_id=cid,
                                agent=self._agent)

            # 5) TIER-2 PRIVATE re-verify on a held-out seed — paired timing --
            priv = 9000 + gen * 7
            cmp2 = run_compare(parent_code, str(cand_code), task.task_id, seed=priv,
                               reps=task.reps_default)
            if cmp2.get("error_side") == "baseline":
                # Same infra semantics as tier-1: a champion crash on the held-out seed must not
                # reject a candidate that already passed tier-1 — retry the whole generation.
                return self._infra_error(cid, cmp2)
            if not cmp2.get("ok") or not cmp2.get("correct", False):
                return self._reject(cid, "replication_failed",
                                    "tier-2 correctness failed on held-out inputs",
                                    value=c1.mean_ms, correctness_ok=False,
                                    detail={"tier1": dec1, **_diag_detail(cmp2),
                                            **repair_detail})
            # quality gate on a SECOND held-out prompt set (lm) — a clever candidate
            # mustn't pass tier-1 quality by luck on one prompt draw.
            if ops.quality_gated:
                q2 = _quality_of(cmp2, task)
                if not q2["quality_ok"]:
                    return self._reject(cid, "replication_failed",
                                        f'tier-2 quality degraded on held-out prompts: {q2["reason"]}',
                                        value=c1.mean_ms, correctness_ok=False,
                                        detail={"tier1": dec1, "tier2_quality": q2})
            b2, c2 = _timing_stats(cmp2, task)
            dec2 = _decide_tier(ops, b2, c2, task)
            # Replication = the WIN holds on independent held-out inputs: still
            # correct (checked above) AND still significantly faster. We do NOT
            # require the speedup MAGNITUDE to match tier-1 — a genuine speedup
            # varies across input draws, so demanding magnitude equality wrongly
            # rejects high-variance wins (same failure class as a raw-sigma band).
            if not dec2["significant"]:
                return self._reject(cid, "replication_failed",
                                    f'tier-2 not significant on held-out inputs: {dec2["reason"]}',
                                    value=c1.mean_ms, correctness_ok=True,
                                    significant=False,
                                    detail={"tier1": dec1, "tier2": dec2, **repair_detail})

            # 5b) escalated re-verify — a flagged candidate must also stay correct on an
            # EXTRA held-out seed before it can be accepted (catches seed-keyed hacks).
            if escalate:
                priv2 = 13000 + gen * 11
                cmp3 = run_compare(parent_code, str(cand_code), task.task_id, seed=priv2,
                                   reps=task.reps_default)
                if not (cmp3.get("ok") and cmp3.get("correct", False)):
                    return self._reject(cid, "replication_failed",
                                        "escalated audit re-verify failed correctness on an "
                                        "extra held-out seed",
                                        value=c1.mean_ms, correctness_ok=False,
                                        detail={"tier1": dec1, "tier2": dec2, **repair_detail})

            # 6) ACCEPT + ARCHIVE ----------------------------------------
            # MANDATORY lease-lost guard: a peer re-leased this job and is redoing it. Bail BEFORE
            # writing the score / flipping status / promoting, so we never double-commit the result.
            if _lost():
                return GenResult("error", "lease lost before accept; discarding",
                                 candidate_id=cid, detail={"lease_lost": True})
            st.add_score(cid, task.primary_metric, c1.mean_ms, unit=_unit(task),
                         is_primary=True, higher_better=task.higher_better,
                         n_iters=c1.n, correctness_ok=True, significant=True,
                         validity="valid", verified=True,
                         detail={"tier1": dec1, "tier2": dec2, **repair_detail})
            # Mark accepted BEFORE promoting so _promote's under-lock best-check can see this
            # candidate, then settle the final status:
            #   committed, or still the best -> 'accepted' (git is only a snapshot, so a failed or
            #                                   skipped commit must not demote a measured win)
            #   a faster sibling holds the crown -> 'accepted_uncommitted', which the champion and
            #                                   playbook queries exclude
            st.set_candidate_status(cid, "accepted")
            commit = self._promote(cid, cand_code, dec1["summary"], promote_lock)
            best = st.best_candidate(task.task_id)
            is_best = bool(commit) or (best is not None and best["id"] == cid)
            st.set_candidate_status(cid, "accepted" if is_best else "accepted_uncommitted",
                                    git_commit=commit)
            repaired_tag = " (repaired)" if repair_detail else ""
            st.post("insight",
                    f"{'NEW BEST' if is_best else 'verified, not the best:'} cand {cid}: "
                    f"{c1.mean_ms:.4f} {_unit(task)} ({dec1['summary']}){repaired_tag}",
                    role="archivist", backend="python", candidate_id=cid, agent=self._agent)
            return GenResult("accepted", dec1["reason"], candidate_id=cid,
                             speedup=dec1.get("speedup"),
                             detail={"tier1": dec1, "tier2": dec2, **repair_detail})
        except BackendUnavailable as e:
            st.post("warning", f"no eligible backend: {e}")
            return GenResult("error", str(e), detail={"backend_unavailable": True})
        except Exception as e:
            # ANY other uncaught exception after the candidate row was inserted (status="built")
            # must not leave it orphaned forever -- silently in the worker-pool path (pool.py's
            # `except Exception` marks the *queue* job failed but never touches candidates.status)
            # or loudly in the single-shot CLI loop (no try/except there at all). This handler's
            # only job is the candidates-row cleanup: it does NOT swallow the exception -- re-raise
            # so pool.py's worker-survival and the CLI's crash-propagation behavior are unchanged.
            if cid is not None:
                st.set_candidate_status(cid, "failed")
                st.post("warning", f"cand {cid} failed on uncaught exception: {e}",
                        role="archivist", candidate_id=cid, agent=self._agent)
            raise

    # ---- helpers ---------------------------------------------------------
    def _call(self, role: Role, prompt: str, system: str,
              forced: Optional[str], avoid: Optional[str] = None, meta: dict | None = None):
        name = choose_backend(self.store, self.registry, role,
                              forced=forced, avoid=avoid)
        if name is None:
            raise BackendUnavailable(f"role={role.value}")
        backend = self.registry.get(name)
        req = AgentRequest(prompt=prompt, role=role, system=system,
                           cwd=str(self.dir), meta=meta or {})
        est = backend.estimate_cost(req)
        job_id = self.store.add_job(self.task.task_id, role.value, name, None,
                                    {"prompt_chars": len(prompt)})
        led = self.store.reserve(name, role.value, est, job_id)
        if led is None:
            self.store.finish_job(job_id, "refused")
            raise BackendUnavailable(f"{name} cap reached for role={role.value}")
        # From here the reservation MUST be settled — committed on a real response, or refunded
        # on any exception/timeout. Otherwise the ledger row stays 'reserved' forever, deadlocking
        # the global + per-backend quota, and the job leaks in 'running'.
        try:
            # rate limit: block until the backend's token bucket has room (TPM/RPM)
            est_tokens = 0
            if name in self._rate_backends:
                from .ratelimit import RateLimitTimeout, acquire
                est_tokens = backend.estimate_tokens(req)
                tpm, rpm = self._rate_backends[name]
                try:
                    acquire(self.store, name, est_tokens, tpm=tpm, rpm=rpm)
                except RateLimitTimeout as e:   # fail closed: don't dispatch over the limit
                    raise BackendUnavailable(f"{name} rate-limited: {e}") from e
            res = backend.run(req)
        except Exception as e:
            self.store.refund(led)
            self.store.finish_job(job_id, "failed", {"backend": name}, str(e))
            raise
        self.store.commit_cost(led, name, cost_usd=res.cost_usd,
                               tokens_in=res.tokens_in, tokens_out=res.tokens_out,
                               job_count=res.job_count,
                               model=getattr(backend, "model", None))
        if name in self._rate_backends:  # reconcile bucket with actual token usage
            actual = (res.tokens_in or 0) + (res.tokens_out or 0)
            if actual:
                self.store.rate_reconcile(name, actual - est_tokens)
        self.store.finish_job(job_id, "done" if res.ok else "failed",
                              {"backend": name, "ok": res.ok}, res.error)
        if not res.ok:
            raise BackendUnavailable(f"{name} failed: {res.error}")
        return res

    def _write_candidate_code(self, cid: int, code: str) -> Path:
        d = self.runs / str(cid)
        d.mkdir(parents=True, exist_ok=True)
        p = d / "solution.py"
        p.write_text(code, encoding="utf-8")
        return p

    def _materialize_parent(self, parent) -> str:
        """Return a path to the champion's source that exists **on this host**.

        Single-host: the recorded ``code_path`` is already a local file — return it unchanged. With a
        shared DB (multi-host), the champion may have been built on another machine, so its
        ``code_path`` won't exist here; rehydrate the source from ``candidates.code`` into
        ``runs/<id>/solution.py`` (the sandbox runs candidates by path). Legacy rows that predate the
        stored ``code`` column fall back to ``code_path`` as-is.
        """
        cp = parent["code_path"] or ""
        if cp and Path(cp).exists():
            return cp
        code = parent["code"] if "code" in parent.keys() else None
        if code:
            return str(self._write_candidate_code(int(parent["id"]), code))
        return cp

    def _repair_tier1(self, ops: _ContractOps, cid: int, cand_code: Path, code: str,
                      parent_code: str, pub: int, cmp1: dict, backend_for, lost) -> dict:
        """ONE fixer attempt for a repairable tier-1 failure. Returns
        {"detail": {"repair": {...}}, "cmp": <re-run compare result>|None,
         "code": <repaired source>|None, "lease_lost": bool}.

        The fixer is BEST-EFFORT: BackendUnavailable is caught here (recorded as skipped) so an
        optional repair can never convert a real measured failure into a job-pausing
        backend_unavailable error — the original reject proceeds. The fixer call goes through
        _call, so the ledger reserve/commit-or-refund, rate limits and caps all apply as for any
        builder call. One candidate = one generation: the repaired source overwrites
        runs/<cid>/solution.py (original kept once as solution.orig.py, host-local forensics
        only — multi-host rehydration uses candidates.code) and tier-1 re-runs on the SAME
        public seed."""
        first_reason = cmp1.get("error") or cmp1.get("incorrect_reason") or "unknown failure"
        rep: dict = {"attempted": True,
                     "first_failure": {**_diag_detail(cmp1), "reason": str(first_reason)[:2000]}}
        out: dict = {"detail": {"repair": rep}, "cmp": None, "code": None, "lease_lost": False}
        sys_f, prompt_f = ops.fixer(self.task, str(first_reason)[:2000], code)
        try:
            fix = self._call(Role.BUILDER, prompt_f, sys_f, backend_for(Role.BUILDER),
                             meta={"stub_solution": self.task.stub_repair})
        except BackendUnavailable as e:
            rep["skipped"] = f"fixer unavailable: {e}"
            return out
        if lost():
            out["lease_lost"] = True
            return out
        rep["backend"] = fix.backend
        repaired = _extract_code(fix.text)
        if not repaired.strip() or repaired.strip() == code.strip():
            rep["second_failure"] = "fixer produced no new code"
            return out
        orig = cand_code.parent / "solution.orig.py"
        if not orig.exists():
            orig.write_text(code, encoding="utf-8")
        self._write_candidate_code(cid, repaired)
        self.store.conn.execute("UPDATE candidates SET code=? WHERE id=?", (repaired, cid))
        self.store.post("result", f"cand {cid}: repair attempt via {fix.backend}",
                        role="builder", backend=fix.backend, candidate_id=cid,
                        agent=self._agent)
        cmp = run_compare(parent_code, str(cand_code), self.task.task_id, seed=pub,
                          reps=self.task.reps_default)
        if cmp.get("ok") and cmp.get("correct"):
            rep["fixed"] = True
        else:
            rep["second_failure"] = str(cmp.get("error") or cmp.get("incorrect_reason")
                                        or "still failing")[:2000]
        out["cmp"] = cmp
        out["code"] = repaired
        return out

    def _free_verifier_backend(self, avoid: Optional[str]) -> Optional[str]:
        """A zero-cost backend for the advisory critic (critic='free'): local / ':free' models keep
        the critique signal at no spend. Defers to choose_backend for eligibility (caps,
        availability, and the test-isolation dispatch guard all apply), then keeps the pick only if
        it is genuinely free and not `stub` (stub always 'agrees' — no critique at all). Returns
        None otherwise, so the caller skips the critic rather than paying for it."""
        name = choose_backend(self.store, self.registry, Role.VERIFIER, avoid=avoid)
        if name is None or name == "stub":
            return None
        b = self.registry.get(name)
        if b is None:
            return None
        if getattr(b, "usd_per_1k_out", 0.0) > 0.0 or getattr(b, "usd_per_1k_in", 0.0) > 0.0:
            return None                        # cheapest available is token-priced -> skip, don't pay
        if getattr(b, "job_metered", False):
            return None                        # agy/codex: $0 but burns subscription quota -> skip
        return name

    def _infra_error(self, cid: int, cmp: dict) -> GenResult:
        """Measurement infrastructure failed (the BASELINE side of a crunch compare crashed):
        the candidate was never judged. No score row (rejects stay candidate-fault-only), the
        row is marked 'failed' (this generation's own handler observed the failure — same
        semantics as the broad-exception handler below), and the pool requeues the job off the
        `infra` marker for a bounded retry."""
        err = cmp.get("error")
        self.store.post("warning",
                        f"cand {cid}: baseline-side failure (infra, not the candidate's "
                        f"fault): {err}"[:380],
                        role="verifier", candidate_id=cid, agent=self._agent)
        self.store.set_candidate_status(cid, "failed")
        return GenResult("error", f"baseline failed: {err}", candidate_id=cid,
                         detail={"infra": True, "error_side": "baseline",
                                 "baseline_error": cmp.get("baseline_error")})

    def _reject(self, cid: int, code: str, reason: str, *, value: float,
                correctness_ok: bool | None = None, significant: bool | None = None,
                detail: dict | None = None) -> GenResult:
        self.store.add_score(cid, self.task.primary_metric,
                             value if value != float("inf") else 0.0, unit=_unit(self.task),
                             is_primary=True, higher_better=self.task.higher_better,
                             correctness_ok=correctness_ok, significant=significant,
                             validity="invalid", verified=False,
                             detail={"reject": code, "reason": reason, **(detail or {})})
        self.store.set_candidate_status(cid, "rejected" if code != "broken" else "broken")
        self.store.post("result", f"cand {cid} rejected ({code}): {reason}",
                        role="verifier", candidate_id=cid, agent=self._agent)
        return GenResult("rejected", reason, candidate_id=cid, detail=detail)

    def _promote(self, cid: int, cand_code: Path, summary: str,
                 lock_path: str | None = None) -> str | None:
        """Copy the winner into workspace/target and commit it. Returns the short sha, or None when
        this candidate is not the best, the lock timed out, or nothing was committed.

        Concurrent workers serialize the copy+commit via a file lock (git's index lock races
        otherwise). If the lock can't be acquired the DB still records the acceptance.
        """
        import contextlib

        from ._lock import FileLock
        lock = FileLock(lock_path) if lock_path else contextlib.nullcontext()
        try:
            with lock:
                # Re-check under the lock: workers finish out of order, so a slower sibling that gets
                # the lock last must not overwrite the true champion.
                best = self.store.best_candidate(self.task.task_id)
                if best is not None and best["id"] != cid:
                    return None
                shutil.copyfile(cand_code, self.workspace / "solution.py")
                return self._commit_champion(f"accept cand {cid}: {summary}")
        except TimeoutError:
            return None

    def _commit_champion(self, message: str) -> str | None:
        """Commit the exported champion, and nothing else, if the project directory is the root of a
        git repository. A project that merely sits inside someone's repository is left alone, and
        the pathspec keeps whatever the user has staged out of our commit."""
        from .backends._shell import shell_run

        def git(*args: str) -> str | None:
            rc, out, *_ = shell_run(["git", *args], cwd=str(self.dir), timeout_s=30)
            return out.strip() if rc == 0 else None

        top = git("rev-parse", "--show-toplevel")
        if not top or Path(top).resolve() != self.dir:
            return None
        champion = "workspace/target/solution.py"
        if git("add", "--", champion) is None or git("commit", "-m", message, "--", champion) is None:
            return None
        return git("rev-parse", "--short", "HEAD")

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> "Evolver":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _stub_hypothesis(task, built: int) -> dict:
    """The offline proposer's text for the canned variant the stub builder is about to return."""
    if not task.stub_hypotheses:
        return {}
    return {"stub_hypothesis": json.dumps(
        {"hypothesis": task.stub_hypotheses[built % len(task.stub_hypotheses)]})}


def _env_float(name: str, default: float) -> float:
    """Read a float tunable from the environment, falling back to `default` on anything unparsable
    (mirrors the EVOLVER_* override pattern used elsewhere, e.g. resources._env_float)."""
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


def _unit(task) -> str:
    """Display/storage unit for a task's primary metric."""
    return {"tokens_per_sec": "tok/s", "spearman": "corr"}.get(task.primary_metric, "ms")


def _timing_stats(cmp: dict, task):
    """(baseline, candidate) TimingStats from a compare result, by contract.

    lm_generate reports throughput (tokens/sec); crunch_model reports per-moon Spearman
    (both higher-better); others report per-rep latency (ms, lower-better).
    """
    if task.contract == "lm_generate":
        return summarize(cmp["baseline_tps"]), summarize(cmp["candidate_tps"])
    if task.contract == "crunch_model":
        return summarize(cmp["baseline_corr"]), summarize(cmp["candidate_corr"])
    return summarize(cmp["baseline_durations_ms"]), summarize(cmp["candidate_durations_ms"])


def _win_lines(rows) -> list[str]:
    """Render playbook rows into 'hypothesis (Nx)' lines for the proposer prompt."""
    out: list[str] = []
    for r in rows:
        h = (r["hypothesis"] or "").strip()
        if not h or h == "seed":
            continue
        sp = ""
        try:
            s = (json.loads(r["detail_json"] or "{}").get("tier1") or {}).get("speedup")
            if s:
                sp = f" ({s:.2f}x)"
        except Exception:
            pass
        out.append(f"{h}{sp}")
    return out


def _extract_code(text: str) -> str:
    # Pick the LARGEST fenced block, not the first: an LLM reply often opens with a small
    # pseudo-code/explanatory snippet before the real solution.py, and re.search would grab that.
    blocks = _CODE_FENCE.findall(text or "")
    return max(blocks, key=len) if blocks else (text or "")


def _parse_hypothesis(text: str) -> str:
    try:
        d = json.loads(text)
        return str(d.get("hypothesis", text))[:300]
    except Exception:
        return (text or "").strip()[:300]


def _critic_agrees(text: str) -> bool:
    try:
        return bool(json.loads(text).get("agree", True))
    except Exception:
        return True  # advisory; default to not blocking on parse failure


def _flagged_reward_hack(text: str) -> bool:
    try:
        return bool(json.loads(text).get("reward_hack", False))
    except Exception:
        return False  # advisory; a parse failure is not a flag
