"""One-shot repair loop for crunch_model tier-1 failures (F2 of the failure-feedback plan).

Why: ~95% of overnight DataCrunch candidates died on REPAIRABLE code faults (bad imports,
API misuse, NaN-emitting models) with no second chance — the cheapest possible fix (one
builder-role call with the error in-prompt) was never attempted. The loop is config-gated
(`[swarm] repair_attempts`, default OFF), scoped to contracts that declare a fixer
(crunch_model only), and keeps one-candidate-per-generation semantics: the fixer rewrites
runs/<cid>/solution.py (original kept as solution.orig.py) and tier-1 re-runs once.

Offline: the stub builder emits task.stub_variants[...] as the (deliberately broken)
candidate and task.stub_repair as the fixer's answer — both monkeypatched per test.
"""
import json
import threading

from evolver.backends.base import Role
from evolver.controller import Evolver, GenResult
from evolver.tasks import get_task

TASK = "crunch_synth"

BROKEN_RAISES = (
    "def train(X, y):\n"
    "    raise ValueError('boom: broken candidate')\n"
    "def infer(model, X):\n"
    "    return X[:, 0]\n"
)

BROKEN_NAN = (
    "import numpy as np\n"
    "def train(X, y):\n"
    "    return None\n"
    "def infer(model, X):\n"
    "    return np.full(X.shape[0], np.nan)\n"
)

BROKEN_OTHER = (
    "def train(X, y):\n"
    "    raise RuntimeError('still broken after repair')\n"
    "def infer(model, X):\n"
    "    return X[:, 0]\n"
)


def _repair_project(tmp_path, *, attempts=1):
    (tmp_path / "evolver.toml").write_text(f"[swarm]\nrepair_attempts = {attempts}\n",
                                           encoding="utf-8")


def _ev(tmp_path, monkeypatch, *, variants, repair, task_id=TASK):
    task = get_task(task_id)
    if variants is not None:
        monkeypatch.setattr(task, "stub_variants", variants)
    monkeypatch.setattr(task, "stub_repair", repair, raising=False)
    ev = Evolver(tmp_path, task_id=task_id)
    ev.init_project()
    return ev


def _builder_jobs(ev):
    return ev.store.conn.execute(
        "SELECT COUNT(*) c FROM jobs WHERE role='builder'").fetchone()["c"]


def _good(task_id=TASK):
    return get_task(task_id).stub_variants[0]   # the known-accepted GOOD variant


def test_repair_off_by_default(tmp_path, monkeypatch):
    good = _good()
    ev = _ev(tmp_path, monkeypatch, variants=[BROKEN_RAISES], repair=good)
    res = ev.run_once(forced_backend="stub")
    assert res.status == "rejected", res
    row = ev.store.conn.execute("SELECT status FROM candidates WHERE id=?",
                                (res.candidate_id,)).fetchone()
    assert row["status"] == "broken"
    assert _builder_jobs(ev) == 1                 # no fixer call was made
    ev.close()


def test_repair_fixes_broken_candidate(tmp_path, monkeypatch):
    good = _good()
    _repair_project(tmp_path)
    ev = _ev(tmp_path, monkeypatch, variants=[BROKEN_RAISES], repair=good)
    res = ev.run_once(forced_backend="stub")
    assert res.status == "accepted", res.reason
    cid = res.candidate_id
    n = ev.store.conn.execute(
        "SELECT COUNT(*) c FROM candidates WHERE generation=1").fetchone()["c"]
    assert n == 1                                  # one candidate = one generation, even repaired
    row = ev.store.conn.execute("SELECT code, status FROM candidates WHERE id=?",
                                (cid,)).fetchone()
    assert row["status"] == "accepted"
    assert row["code"].strip() == good.strip()     # the repaired code is the candidate's code
    orig = tmp_path / "runs" / str(cid) / "solution.orig.py"
    assert orig.exists()
    assert orig.read_text(encoding="utf-8").strip() == BROKEN_RAISES.strip()
    detail = json.loads(ev.store.conn.execute(
        "SELECT detail_json FROM scores WHERE candidate_id=? AND is_primary=1",
        (cid,)).fetchone()["detail_json"])
    assert detail["repair"]["attempted"] is True
    assert _builder_jobs(ev) == 2                  # builder + fixer
    ev.close()


def test_repair_fixes_defective_predictions(tmp_path, monkeypatch):
    """The incorrect path (defective predictions, not a crash) is equally repairable."""
    good = _good()
    _repair_project(tmp_path)
    ev = _ev(tmp_path, monkeypatch, variants=[BROKEN_NAN], repair=good)
    res = ev.run_once(forced_backend="stub")
    assert res.status == "accepted", res.reason
    ev.close()


def test_repair_failure_records_both_errors(tmp_path, monkeypatch):
    _repair_project(tmp_path)
    ev = _ev(tmp_path, monkeypatch, variants=[BROKEN_RAISES], repair=BROKEN_OTHER)
    res = ev.run_once(forced_backend="stub")
    assert res.status == "rejected", res
    row = ev.store.conn.execute("SELECT status FROM candidates WHERE id=?",
                                (res.candidate_id,)).fetchone()
    assert row["status"] == "broken"
    detail = json.loads(ev.store.conn.execute(
        "SELECT detail_json FROM scores WHERE candidate_id=? AND is_primary=1",
        (res.candidate_id,)).fetchone()["detail_json"])
    rep = detail["repair"]
    assert rep["attempted"] is True
    assert "boom: broken candidate" in json.dumps(rep["first_failure"])
    assert "still broken" in json.dumps(rep["second_failure"])
    ev.close()


def test_repair_not_attempted_for_tie(tmp_path, monkeypatch):
    """A tie is working code that didn't win — nothing to repair; never spend a fixer call."""
    task = get_task(TASK)
    _repair_project(tmp_path)
    # the seed itself as candidate -> runs fine, gains nothing -> tie_or_slower
    ev = _ev(tmp_path, monkeypatch, variants=[task.seed_solution], repair=_good())
    res = ev.run_once(forced_backend="stub")
    assert res.status == "rejected", res
    assert _builder_jobs(ev) == 1
    ev.close()


def test_repair_not_attempted_for_baseline_infra(tmp_path, monkeypatch):
    _repair_project(tmp_path)
    ev = _ev(tmp_path, monkeypatch, variants=[BROKEN_RAISES], repair=_good())
    monkeypatch.setattr("evolver.controller.run_compare",
                        lambda *a, **k: {"ok": False, "error": "baseline failed: boom",
                                         "error_side": "baseline"})
    res = ev.run_once(forced_backend="stub")
    assert res.status == "error", res
    assert (res.detail or {}).get("infra") is True
    assert _builder_jobs(ev) == 1
    ev.close()


def test_repair_backend_unavailable_falls_back(tmp_path, monkeypatch):
    """stub_repair='' makes the stub fixer return empty -> _call raises BackendUnavailable.
    The repair is best-effort: the ORIGINAL measured failure must proceed as a normal reject,
    never a job-pausing 'backend_unavailable' error, and no ledger row may stay 'reserved'."""
    _repair_project(tmp_path)
    ev = _ev(tmp_path, monkeypatch, variants=[BROKEN_RAISES], repair="")
    res = ev.run_once(forced_backend="stub")
    assert res.status == "rejected", res
    assert not (res.detail or {}).get("backend_unavailable")
    stuck = ev.store.conn.execute(
        "SELECT COUNT(*) c FROM ledger WHERE phase='reserved'").fetchone()["c"]
    assert stuck == 0
    ev.close()


def test_repair_lease_lost_bails(tmp_path, monkeypatch):
    """A peer re-leased the job mid-repair: bail before re-verifying/accepting (same contract
    as the existing post-builder lease check) — the row stays 'built' for the reconciler."""
    _repair_project(tmp_path)
    ev = _ev(tmp_path, monkeypatch, variants=[BROKEN_RAISES], repair=_good())
    lost = threading.Event()
    orig_call = Evolver._call
    seen = {"builder_calls": 0}

    def tripping_call(self, role, prompt, system, forced, avoid=None, meta=None):
        res = orig_call(self, role, prompt, system, forced, avoid=avoid, meta=meta)
        if role == Role.BUILDER:
            seen["builder_calls"] += 1
            if seen["builder_calls"] == 2:        # the fixer call
                lost.set()
        return res

    monkeypatch.setattr(Evolver, "_call", tripping_call)
    res = ev.run_once(forced_backend="stub", lease_lost=lost)
    assert res.status == "error", res
    assert (res.detail or {}).get("lease_lost") is True
    row = ev.store.conn.execute("SELECT status FROM candidates WHERE id=?",
                                (res.candidate_id,)).fetchone()
    assert row["status"] == "built"
    n = ev.store.conn.execute("SELECT COUNT(*) c FROM scores WHERE candidate_id=?",
                              (res.candidate_id,)).fetchone()["c"]
    assert n == 0
    ev.close()


def test_repair_scoped_to_crunch(tmp_path, monkeypatch):
    """A non-crunch contract has no fixer: repair config on changes nothing (byte-identity)."""
    _repair_project(tmp_path)
    ev = Evolver(tmp_path, task_id="example_vecops")
    ev.init_project()
    monkeypatch.setattr("evolver.controller.run_compare",
                        lambda *a, **k: {"ok": False, "error": "boom"})
    res = ev.run_once(forced_backend="stub")
    assert res.status == "rejected", res
    assert _builder_jobs(ev) == 1
    ev.close()


def test_pool_requeues_infra_error(tmp_path, monkeypatch):
    """The pool retries a generation whose measurement infra failed (bounded by the job's
    existing attempts/max_attempts), instead of counting it as done."""
    from evolver import pool as pool_mod

    ev = Evolver(tmp_path, task_id=TASK)
    ev.init_project()
    ev.store.enqueue_generations(TASK, 1, backend="stub")
    ev.close()

    infra = GenResult("error", "baseline failed: boom", candidate_id=None,
                      detail={"infra": True, "error_side": "baseline"})
    monkeypatch.setattr(Evolver, "run_once", lambda self, **kw: infra)
    pool_mod.drain_queue(str(tmp_path), TASK, "w-test")

    ev2 = Evolver(tmp_path, task_id=TASK)
    job = ev2.store.conn.execute(
        "SELECT status, attempts, max_attempts FROM gen_jobs").fetchone()
    assert job["status"] == "failed"               # retried until attempts exhausted, then failed
    assert job["attempts"] == job["max_attempts"]
    ev2.close()
