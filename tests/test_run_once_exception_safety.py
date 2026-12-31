"""An uncaught exception mid-generation must not leave a candidate row stuck at status='built'.

Two layers: `run_once` marks the row 'failed' and re-raises, and `Store.reconcile_stuck_built` sweeps
up at process start what that can't catch (SIGKILL, power loss).
"""
from __future__ import annotations

import time

import pytest

from evolver.controller import Evolver


def _last_candidate(ev: Evolver, task_id: str):
    return ev.store.conn.execute(
        "SELECT * FROM candidates WHERE task_id=? ORDER BY id DESC LIMIT 1",
        (task_id,)).fetchone()


# ---- run_once exception safety --------------------------------------------------

def test_mid_generation_exception_marks_candidate_failed_not_built(tmp_path, monkeypatch):
    ev = Evolver(tmp_path)
    ev.init_project()
    task_id = ev.task.task_id

    def boom(*args, **kwargs):
        raise RuntimeError("simulated mid-generation failure")

    # run_compare runs after the candidate insert, and RuntimeError is not BackendUnavailable.
    monkeypatch.setattr("evolver.controller.run_compare", boom)

    with pytest.raises(RuntimeError, match="simulated mid-generation failure"):
        ev.run_once(forced_backend="stub")

    row = _last_candidate(ev, task_id)
    assert row is not None, "the candidate insert itself must have happened"
    assert row["status"] != "built", (
        "candidate row is orphaned at status='built'")
    assert row["status"] == "failed"
    ev.close()


def test_mid_generation_exception_posts_blackboard_warning(tmp_path, monkeypatch):
    """The exception handler must surface the failure on the blackboard (matching the
    existing st.post(...) warning convention used elsewhere in controller.py), not just
    silently mutate the row."""
    ev = Evolver(tmp_path)
    ev.init_project()
    task_id = ev.task.task_id

    def boom(*args, **kwargs):
        raise RuntimeError("simulated mid-generation failure")

    monkeypatch.setattr("evolver.controller.run_compare", boom)

    with pytest.raises(RuntimeError):
        ev.run_once(forced_backend="stub")

    cid = _last_candidate(ev, task_id)["id"]
    posts = ev.store.conn.execute(
        "SELECT * FROM blackboard WHERE candidate_id=? AND kind='warning' "
        "ORDER BY id DESC LIMIT 1", (cid,)).fetchall()
    assert posts, "expected a warning posted to the blackboard for the failed candidate"
    ev.close()


def test_backend_unavailable_path_is_unchanged(tmp_path, monkeypatch):
    """Scope guard: BackendUnavailable must keep going through the EXISTING handler (a
    GenResult('error', ...) return, no row mutation, no re-raise) -- the new broad
    except is strictly an ADDITION after it, not a replacement."""
    from evolver.controller import BackendUnavailable

    ev = Evolver(tmp_path)
    ev.init_project()

    def boom(*args, **kwargs):
        raise BackendUnavailable("simulated backend outage")

    monkeypatch.setattr("evolver.controller.run_compare", boom)

    res = ev.run_once(forced_backend="stub")   # must NOT raise
    assert res.status == "error"
    assert res.detail and res.detail.get("backend_unavailable") is True
    ev.close()


def test_normal_rejection_path_still_routes_through_reject(tmp_path):
    """Scope guard: an ordinary negative result (a slower/tied stub variant) must still
    go through `_reject` and end up 'rejected' -- untouched by this task's new except
    clause, which only fires on an actual uncaught exception."""
    ev = Evolver(tmp_path)
    ev.init_project()
    ev.run_once(forced_backend="stub")          # gen 1: faster -> accepted
    res = ev.run_once(forced_backend="stub")    # gen 2: slower variant -> rejected
    assert res.status == "rejected"
    row = _last_candidate(ev, ev.task.task_id)
    assert row["status"] in ("rejected", "broken")
    ev.close()


# ---- 3b: startup reconciliation sweep ------------------------------------------------

def test_reconcile_stuck_built_sweeps_old_row_leaves_fresh_row(tmp_path):
    """A 'built' row older than the threshold is orphan debris (3a's try/except didn't
    run -- e.g. a SIGKILL) and must be swept to a distinct status. A 'built' row YOUNGER
    than the threshold may be a legitimately in-flight candidate in a concurrently
    running worker and must be left completely alone."""
    ev = Evolver(tmp_path)
    ev.init_project()
    task_id = ev.task.task_id

    old_cid = ev.store.add_candidate(task_id, parent_id=None, generation=1,
                                     code_path="", hypothesis="stuck", status="built")
    # Backdate created_at well past the threshold -- directly via the Store's own
    # connection (no public API for backdating; this mirrors how other tests seed rows,
    # e.g. test_leases.py / test_lifecycle.py poke candidates/gen_jobs columns directly).
    old_created = time.time() - 7200.0   # 2h ago
    ev.store.conn.execute("UPDATE candidates SET created_at=? WHERE id=?",
                          (old_created, old_cid))

    fresh_cid = ev.store.add_candidate(task_id, parent_id=None, generation=1,
                                       code_path="", hypothesis="in-flight", status="built")
    # fresh_cid keeps its real (just-now) created_at -- still well within any plausible
    # single-generation runtime.

    n = ev.store.reconcile_stuck_built(max_age_s=3600.0)
    assert n == 1, "exactly the one old row should have been swept"

    old_row = ev.store.get_candidate(old_cid)
    fresh_row = ev.store.get_candidate(fresh_cid)
    assert old_row["status"] != "built"
    assert old_row["status"] != "failed", (
        "the sweep's status must be distinguishable from 3a's explicit 'failed'")
    assert fresh_row["status"] == "built", (
        "a young 'built' row may be legitimately in-flight and must not be touched")
    ev.close()


def test_reconcile_stuck_built_runs_at_evolver_init(tmp_path):
    """Insurance only helps if it actually runs on every process start. Seed an old
    'built' row directly via the Store BEFORE constructing a fresh Evolver against the
    same project dir, then assert the sweep already ran by the time __init__ returns."""
    # First Evolver: create the project + an old stuck row, then close (simulating the
    # process that died mid-generation and never got to call reconcile itself).
    ev1 = Evolver(tmp_path)
    ev1.init_project()
    task_id = ev1.task.task_id
    stuck_cid = ev1.store.add_candidate(task_id, parent_id=None, generation=1,
                                        code_path="", hypothesis="orphaned",
                                        status="built")
    ev1.store.conn.execute("UPDATE candidates SET created_at=? WHERE id=?",
                           (time.time() - 7200.0, stuck_cid))
    ev1.close()

    # Second Evolver: a fresh process start against the SAME project dir/db.
    ev2 = Evolver(tmp_path)
    row = ev2.store.get_candidate(stuck_cid)
    assert row["status"] != "built", (
        "Evolver.__init__ must sweep stuck 'built' rows on every process start")
    ev2.close()
