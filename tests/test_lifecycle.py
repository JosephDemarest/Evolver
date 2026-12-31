"""Connection lifecycle: Store/Evolver are context managers, and the CLI helpers that bail out
with typer.Exit close their connection first (no leaked sqlite handle / orphaned WAL files)."""
from __future__ import annotations

import pytest
import typer

from evolver.cli import _require_init, _store
from evolver.controller import Evolver
from evolver.store import Store


def test_store_is_context_manager(tmp_path):
    with Store(tmp_path / "e.db") as st:
        st.init_schema()
        assert st.get_config("missing", "default") == "default"
    with pytest.raises(Exception):
        st.conn.execute("SELECT 1")          # closed on __exit__


def test_evolver_is_context_manager(tmp_path):
    with Evolver(str(tmp_path), "example_vecops") as ev:
        ev.init_project()
    with pytest.raises(Exception):
        ev.store.conn.execute("SELECT 1")    # closed on __exit__


def test_require_init_closes_connection_before_exit(tmp_path):
    st = _store(str(tmp_path))               # uninitialized project (no config_kv table)
    with pytest.raises(typer.Exit):
        _require_init(st)
    with pytest.raises(Exception):
        st.conn.execute("SELECT 1")          # connection was closed before bailing


# --- promotion ordering / reclassification ----------------------
def _cand_row(ev, cid):
    return ev.store.conn.execute(
        "SELECT status, git_commit FROM candidates WHERE id=?", (cid,)).fetchone()


def test_promotion_failure_marks_accepted_uncommitted(tmp_path, monkeypatch):
    """A SUPERSEDED candidate (promotion declined because a faster sibling already holds the
    championship under the lock) is reclassified 'accepted_uncommitted' so the champion/playbook
    queries (status='accepted') don't surface a slower row that lost the promotion race."""
    ev = Evolver(str(tmp_path), "example_vecops")
    ev.init_project()
    task_id = ev.task.task_id

    def fake_promote(self, cid, cand_code, summary, lock_path=None):
        # Simulate a concurrent worker that committed a FASTER candidate during our promote: inject
        # an accepted+verified sibling whose primary latency beats ours, then decline (return None)
        # exactly as the real _promote does under the lock when it isn't the global best.
        sib = self.store.add_candidate(task_id, parent_id=None, generation=1,
                                       code_path="", hypothesis="faster sibling",
                                       builder_backend="x", status="accepted")
        self.store.add_score(sib, self.task.primary_metric, 0.0001, unit="ms", is_primary=True,
                             higher_better=False, correctness_ok=True, significant=True,
                             validity="valid", verified=True)
        return None

    monkeypatch.setattr(Evolver, "_promote", fake_promote)
    res = ev.run_once(forced_backend="stub")
    assert res.status == "accepted", res.reason
    row = _cand_row(ev, res.candidate_id)
    assert row["status"] == "accepted_uncommitted"     # superseded -> excluded from champion
    assert row["git_commit"] is None
    best = ev.store.best_candidate(task_id)
    assert best is not None and best["id"] != res.candidate_id   # the faster sibling is champion
    ev.close()


def test_promotion_gitfail_when_still_best_keeps_accepted(tmp_path, monkeypatch):
    """If _promote returns None but THIS candidate is still the global best (git snapshot merely
    failed/timed-out), it must stay 'accepted' — a missing git snapshot must not demote a real win,
    so the offline/no-git loop still advances its champion (the DB records acceptance; git is only a
    snapshot, per _promote's contract)."""
    ev = Evolver(str(tmp_path), "example_vecops")
    ev.init_project()
    monkeypatch.setattr(Evolver, "_promote", lambda self, *a, **k: None)  # git snapshot failed
    res = ev.run_once(forced_backend="stub")
    assert res.status == "accepted", res.reason
    row = _cand_row(ev, res.candidate_id)
    assert row["status"] == "accepted" and row["git_commit"] is None
    best = ev.store.best_candidate("example_vecops")
    assert best is not None and best["id"] == res.candidate_id   # still the champion
    ev.close()


def test_successful_promotion_marks_accepted_with_sha(tmp_path, monkeypatch):
    """A successful promotion records status='accepted' and the returned git sha."""
    ev = Evolver(str(tmp_path), "example_vecops")
    ev.init_project()
    monkeypatch.setattr(Evolver, "_promote", lambda self, *a, **k: "deadbee")  # promotion ok
    res = ev.run_once(forced_backend="stub")
    assert res.status == "accepted", res.reason
    row = _cand_row(ev, res.candidate_id)
    assert row["status"] == "accepted" and row["git_commit"] == "deadbee"
    ev.close()
