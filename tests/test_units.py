"""Display unit labels follow the task's metric (tok/s, corr) instead of a hardcoded 'ms' for the
champion line and dashboard. Per-row leaderboard already used the stored unit."""
from __future__ import annotations

from evolver.dashboard import _state
from evolver.store import Store


def test_best_candidate_returns_primary_unit(tmp_path):
    st = Store(tmp_path / "e.db")
    st.init_schema()
    cid = st.add_candidate("t", None, 0, "", status="accepted")
    st.add_score(cid, "tokens_per_sec", 123.0, unit="tok/s", is_primary=True,
                 higher_better=True, validity="valid", verified=True)
    best = st.best_candidate("t")
    assert best["primary_unit"] == "tok/s"        # was unavailable -> status line hardcoded 'ms'
    st.close()


def test_dashboard_state_exposes_unit(tmp_path):
    st = Store(tmp_path / "evolver.db")
    st.init_schema()
    cid = st.add_candidate("crunch_synth", None, 0, "", status="accepted")
    st.add_score(cid, "spearman", 0.05, unit="corr", is_primary=True,
                 higher_better=True, validity="valid", verified=True)
    st.close()
    state = _state(str(tmp_path), "crunch_synth")
    assert state["unit"] == "corr"                # dashboard champion + leaderboard header use this
