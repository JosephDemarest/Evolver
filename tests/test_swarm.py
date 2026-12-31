"""Heterogeneous swarm: AgentSpec routing, roster parsing, and a real mixed run.

Everything runs on the offline `stub` backend (zero cost). Cross-backend mixing is
proven with a second deterministic backend `fake` (a stub instance under a new name).
"""
import pytest

from evolver.backends.base import AgentSpec, Role
from evolver.controller import Evolver
from evolver.pool import run_swarm
from evolver.store import Store
from evolver.swarm import Agent, distinct_backends, parse_roster, roster_from_config


# ---- A1: AgentSpec routing + attribution --------------------------------------

def test_agentspec_default_backend_matches_forced(tmp_path):
    ev = Evolver(tmp_path)
    ev.init_project()
    res = ev.run_once(spec=AgentSpec(name="alpha", default_backend="stub"))
    assert res.status == "accepted", res.reason
    cand = ev.store.get_candidate(res.candidate_id)
    assert cand["agent"] == "alpha"
    assert cand["proposer_backend"] == "stub"
    ev.close()


def test_agentspec_role_backends_plumb_per_role(tmp_path):
    ev = Evolver(tmp_path)
    ev.init_project()
    spec = AgentSpec(name="mix", role_backends={
        Role.PROPOSER: "stub", Role.BUILDER: "stub", Role.VERIFIER: "stub"})
    res = ev.run_once(spec=spec)
    assert res.status == "accepted", res.reason
    cand = ev.store.get_candidate(res.candidate_id)
    assert cand["proposer_backend"] == "stub"
    assert cand["builder_backend"] == "stub"
    assert cand["verifier_backend"] == "stub"     # critic backend recorded
    ev.close()


def test_spec_none_is_unchanged(tmp_path):
    ev = Evolver(tmp_path)
    ev.init_project()
    res = ev.run_once(forced_backend="stub")
    assert res.status == "accepted", res.reason
    cand = ev.store.get_candidate(res.candidate_id)
    assert cand["agent"] is None                  # no agent identity in the legacy path
    ev.close()


# ---- A2: roster parsing -------------------------------------------------------

def test_parse_roster_counts_and_names():
    roster = parse_roster("stub*2,local*1")
    assert [a.name for a in roster] == ["stub#1", "stub#2", "local#1"]
    assert [a.backend for a in roster] == ["stub", "stub", "local"]


def test_parse_roster_personas():
    roster = parse_roster("local:aggressive*2,azure_gpt54:conservative")
    assert roster[0] == Agent(name="local#1", backend="local", persona="aggressive")
    assert roster[2].backend == "azure_gpt54"
    assert roster[2].persona == "conservative"


def test_parse_roster_rejects_garbage():
    with pytest.raises(ValueError):
        parse_roster("")
    with pytest.raises(ValueError):
        parse_roster("bad token!!")


def test_roster_from_config_resolution():
    cfg = {"swarm": {"agents": "stub*1"}}
    assert [a.backend for a in roster_from_config(cfg)] == ["stub"]
    assert len(roster_from_config(cfg, "stub*3")) == 3      # override wins
    assert roster_from_config({"swarm": {}}) == []


def test_distinct_backends_dedupe_in_order():
    assert distinct_backends(parse_roster("stub*2,fake*1,stub*1")) == ["stub", "fake"]


# ---- A2: end-to-end swarm runs ------------------------------------------------

def test_run_swarm_attributes_agents(tmp_path):
    ev = Evolver(tmp_path)
    ev.init_project()
    ev.close()
    run_swarm(str(tmp_path), "example_vecops", 2, parse_roster("stub*2"))

    st = Store(tmp_path / "evolver.db")
    rows = st.conn.execute(
        "SELECT agent FROM candidates WHERE generation>=1").fetchall()
    assert rows                                   # generations produced candidates
    agents = {r["agent"] for r in rows}
    assert agents <= {"stub#1", "stub#2"}
    assert None not in agents                     # every swarm candidate is attributed
    st.close()


def _register_fake(monkeypatch):
    """Register a second deterministic backend `fake` (a stub under a new name)."""
    from evolver.backends import registry as reg
    from evolver.backends.stub import StubBackend

    def make_fake(name, cfg):
        b = StubBackend()
        b.name = name                             # run() reports backend=name
        return b
    monkeypatch.setitem(reg._BUILTIN, "fake", make_fake)


def test_swarm_pauses_exhausted_backend_without_breaking(tmp_path, monkeypatch):
    # 'capped' is enabled but cap_jobs=0 -> immediately out of usage. Its jobs must be
    # PAUSED (not failed, not crash), while the healthy agent keeps working.
    _register_fake(monkeypatch)  # not used here, but harmless
    from evolver.backends import registry as reg
    from evolver.backends.stub import StubBackend

    def make(n, cfg):
        b = StubBackend()
        b.name = n
        return b
    monkeypatch.setitem(reg._BUILTIN, "capped", make)
    (tmp_path / "evolver.toml").write_text(
        "[backends.capped]\nenabled = true\ncap_jobs = 0\n", encoding="utf-8")

    ev = Evolver(tmp_path)
    ev.init_project()
    ev.close()
    run_swarm(str(tmp_path), "example_vecops", 4,
              parse_roster("stub*1,capped*1"), workers=2)

    st = Store(tmp_path / "evolver.db")
    counts = st.queue_counts("example_vecops")
    assert counts.get("paused", 0) >= 1            # the exhausted backend's jobs paused
    assert counts.get("done", 0) >= 1              # the healthy agent kept going
    n_stub = st.conn.execute(
        "SELECT COUNT(*) n FROM candidates WHERE agent='stub#1'").fetchone()["n"]
    assert n_stub >= 1                             # stub still produced work
    st.close()


def test_run_swarm_role_split_mixes_backends(tmp_path, monkeypatch):
    _register_fake(monkeypatch)
    (tmp_path / "evolver.toml").write_text(
        "[backends.fake]\nenabled = true\ncap_jobs = 100000\n", encoding="utf-8")

    ev = Evolver(tmp_path)
    ev.init_project()
    ev.close()
    run_swarm(str(tmp_path), "example_vecops", 2,
              parse_roster("stub*1,fake*1"), role_split=True)

    st = Store(tmp_path / "evolver.db")
    rows = st.conn.execute(
        "SELECT proposer_backend, builder_backend, verifier_backend "
        "FROM candidates WHERE generation>=1").fetchall()
    used = set()
    for r in rows:
        used |= {r["proposer_backend"], r["builder_backend"], r["verifier_backend"]}
    used.discard(None)
    assert {"stub", "fake"} <= used, used         # ONE run mixed both backends across roles
    st.close()
