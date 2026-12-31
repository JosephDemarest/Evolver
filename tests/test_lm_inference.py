"""Model-quality gate: token-match + per-step KL on a tiny deterministic causal LM.

Proves the gate distinguishes the three outcomes on the bundled CPU demo:
  FAST (KV-cache) → equivalent + faster; DEGRADE (dropped norm) → faster but lossy;
  SLOWER (redundant) → equivalent but slow.
"""
import os

import pytest

pytest.importorskip("torch")
os.environ["EVOLVER_DEVICE"] = "cpu"

from evolver.sandbox import run_compare                     # noqa: E402
from evolver.stats import summarize                          # noqa: E402
from evolver.tasks import get_task                           # noqa: E402

TASK = "lm_tiny_local"


def _write(tmp_path, name, src):
    p = tmp_path / name
    p.write_text(src, encoding="utf-8")
    return str(p)


def _variants(tmp_path):
    t = get_task(TASK)
    seed = _write(tmp_path, "seed.py", t.seed_solution)
    fast = _write(tmp_path, "fast.py", t.stub_variants[0])
    slower = _write(tmp_path, "slower.py", t.stub_variants[1])
    degrade = _write(tmp_path, "degrade.py", t.stub_variants[2])
    return t, seed, fast, slower, degrade


def test_lm_task_registered():
    t = get_task(TASK)
    assert t.contract == "lm_generate"
    assert t.primary_metric == "tokens_per_sec" and t.higher_better is True


def test_compare_fast_is_equivalent_and_faster(tmp_path):
    t, seed, fast, _slower, _degrade = _variants(tmp_path)
    r = run_compare(seed, fast, TASK, seed=5, reps=t.reps_default)
    assert r.get("ok"), r
    assert r["quality_ok"] is True, r
    assert r["token_match"] == 1.0
    assert r["mean_kl"] < 1e-6
    b, c = summarize(r["baseline_tps"]), summarize(r["candidate_tps"])
    assert c.mean_ms > b.mean_ms                              # higher tok/s (faster)


def test_compare_fast_speedup_is_decisive(tmp_path):
    """At the configured task size the KV-cache win must sit well clear of the noise band. At
    max_new_tokens=20 it was ~1.06x, inside the 3-sigma tie band."""
    t, seed, fast, _slower, _degrade = _variants(tmp_path)
    r = run_compare(seed, fast, TASK, seed=5, reps=t.reps_default)
    assert r.get("ok"), r
    b, c = summarize(r["baseline_tps"]), summarize(r["candidate_tps"])
    speedup = c.mean_ms / b.mean_ms              # tok/s ratio (the higher_better LM metric)
    assert speedup >= 1.4, (f"FAST win must be decisive, got {speedup:.2f}x "
                            f"(baseline_tps={r['baseline_tps']}, candidate_tps={r['candidate_tps']})")


def test_compare_degrade_fails_quality_gate(tmp_path):
    t, seed, _fast, _slower, degrade = _variants(tmp_path)
    r = run_compare(seed, degrade, TASK, seed=5, reps=t.reps_default)
    assert r.get("ok"), r
    assert r["quality_ok"] is False, r                        # the core proof
    assert (r["token_match"] < t.min_token_match) or (r["mean_kl"] > t.max_mean_kl)


_LM_QUALITY_THEN_GARBAGE = '''\
import torch
import torch.nn as nn


class ModelNew(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.m = base_model
        self._calls = 0

    def forward(self, ids):                       # no step_logits -> full re-forward each step
        self._calls += 1
        out = self.m(ids)
        # correct for the first decode (the quality check = max_new forward calls), garbage after
        # (the timed reps) -- the LM version of "pass correctness, cheat the benchmark".
        return out if self._calls <= 64 else torch.zeros_like(out)
'''


def test_lm_timed_reps_validated(tmp_path):
    """Finding 2 for the LM contract: a ModelNew that matches the reference on the quality decode but
    emits garbage during the TIMED decodes is caught -- the supervisor token-matches every timed rep
    and reports the worst, so quality_ok is False."""
    t, seed, _fast, _slower, _degrade = _variants(tmp_path)
    assert t.max_new_tokens == 64                                # the threshold baked into the stub
    sol = _write(tmp_path, "qtg.py", _LM_QUALITY_THEN_GARBAGE)
    r = run_compare(seed, sol, TASK, seed=5, reps=t.reps_default)
    assert r.get("quality_ok") is False, r


def test_compare_slower_is_equivalent_but_slow(tmp_path):
    t, seed, _fast, slower, _degrade = _variants(tmp_path)
    r = run_compare(seed, slower, TASK, seed=5, reps=t.reps_default)
    assert r.get("ok"), r
    assert r["quality_ok"] is True                            # exact, so quality is fine
    b, c = summarize(r["baseline_tps"]), summarize(r["candidate_tps"])
    assert c.mean_ms < b.mean_ms                              # lower tok/s (slower)


def test_lm_loop_gate_offline(tmp_path):
    """End-to-end: the offline loop accepts FAST, rejects SLOWER (speed) and the
    quality-degrading DEGRADE (quality) — the headline safe-optimization proof."""
    import json

    from evolver.controller import Evolver

    ev = Evolver(tmp_path, task_id=TASK)
    ev.init_project()
    g1 = ev.run_once(forced_backend="stub")                  # FAST → accepted (faster + equiv)
    assert g1.status == "accepted", g1.reason
    g2 = ev.run_once(forced_backend="stub")                  # SLOWER → rejected (speed gate)
    assert g2.status == "rejected", g2.reason
    g3 = ev.run_once(forced_backend="stub")                  # DEGRADE → rejected (quality gate)
    assert g3.status == "rejected", g3.reason
    score = ev.store.conn.execute(
        "SELECT detail_json FROM scores WHERE candidate_id=?", (g3.candidate_id,)).fetchone()
    assert json.loads(score["detail_json"]).get("reject") == "quality_degraded"
    assert ev.store.total_spent_usd() == 0.0                 # stub never spends
    ev.close()
