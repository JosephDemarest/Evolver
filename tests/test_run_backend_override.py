"""Three coupled bring-up bugs found while deploying the swarm to a fresh host:

  A. `--backend X` must pin the classic single-backend path EVEN when `[swarm].agents` is configured
     (a fresh box inherits the committed roster via evolver.toml; `evolver run --backend stub` was
     silently running that 88-agent roster instead of stub).
  B. An enabled-but-UNAVAILABLE backend (API key / CLI / local server absent) must be treated as
     "cannot dispatch" so the pool pauses+drains it (bounded by max_attempts) instead of falling into
     run_once, raising BackendUnavailable, and getting refund-paused forever (the 24-min livelock).
  C. An explicit `--workers 1` must be honored, not treated as "unset" and overridden by autosize.
"""
from __future__ import annotations

from types import SimpleNamespace

from typer.testing import CliRunner

from evolver.cli import app
from evolver.controller import GenResult
from evolver.resources import AutoSizing

runner = CliRunner()


def _init(tmp_path):
    r = runner.invoke(app, ["init", "--project", str(tmp_path), "--task", "example_vecops"])
    assert r.exit_code == 0, r.output


def _no_real_run(monkeypatch):
    monkeypatch.setattr("evolver.controller.Evolver.run_once",
                        lambda self, **k: GenResult("rejected", "stubbed-in-test"))


# ---- A: --backend overrides a configured roster ------------------------------------------------

def test_backend_flag_overrides_configured_roster(tmp_path, monkeypatch):
    _init(tmp_path)
    (tmp_path / "evolver.toml").write_text('[swarm]\nagents = "azure_gpt54*3,agy*2,codex*2"\n',
                                           encoding="utf-8")
    seen = {"swarm": 0, "pool": 0}
    monkeypatch.setattr("evolver.pool.run_swarm",
                        lambda *a, **k: seen.__setitem__("swarm", seen["swarm"] + 1))
    monkeypatch.setattr("evolver.pool.run_pool",
                        lambda *a, **k: seen.__setitem__("pool", seen["pool"] + 1))
    r = runner.invoke(app, ["run", "--backend", "stub", "--workers", "2", "--no-auto",
                            "--loops", "1", "--project", str(tmp_path)])
    assert r.exit_code == 0, r.output
    assert seen["swarm"] == 0, "a configured roster must NOT hijack an explicit --backend run"
    assert seen["pool"] == 1, "explicit --backend should take the classic pool path"


def test_explicit_agents_still_uses_swarm(tmp_path, monkeypatch):
    _init(tmp_path)
    seen = {"swarm": 0}
    monkeypatch.setattr("evolver.pool.run_swarm", lambda *a, **k: seen.__setitem__("swarm", 1))
    r = runner.invoke(app, ["run", "--agents", "stub*2", "--no-auto", "--loops", "1",
                            "--project", str(tmp_path)])
    assert r.exit_code == 0, r.output
    assert seen["swarm"] == 1, "--agents must still opt into the heterogeneous swarm"


# ---- B: an unavailable backend can't be dispatched (so the pool won't livelock) ----------------

def test_unavailable_backend_is_not_dispatchable(tmp_path):
    from evolver.pool import _cannot_dispatch
    from evolver.store import Store

    st = Store(tmp_path / "evolver.db")
    st.init_schema()
    st.ensure_backend("ghost", enabled=True)        # enabled in backend_state...

    def reg(available):
        b = SimpleNamespace(is_available=lambda: available)
        return SimpleNamespace(get=lambda name: b if name == "ghost" else None)

    try:
        assert _cannot_dispatch(st, reg(False), "ghost") is True   # ...but unavailable -> can't dispatch
        assert _cannot_dispatch(st, reg(True), "ghost") is False    # enabled + available -> dispatchable
        assert _cannot_dispatch(st, reg(True), "missing") is True    # not in the registry -> can't
        assert _cannot_dispatch(st, reg(True), None) is False        # no bound backend -> policy decides
    finally:
        st.close()


# ---- C: explicit --workers 1 is honored --------------------------------------------------------

def test_explicit_workers_one_is_honored(tmp_path, monkeypatch):
    _init(tmp_path)
    _no_real_run(monkeypatch)
    # Force autosize to WANT many workers, so an honored --workers 1 is observable (vs the bug that
    # treated 1 as "unset" and replaced it with the auto-sized count).
    monkeypatch.setattr("evolver.resources.autosize", lambda **k: AutoSizing(8, 2, 4.0, 32.0, 8.0))
    monkeypatch.setattr("evolver.resources.apply_to_env", lambda sz: None)
    seen = {"pool": 0}
    monkeypatch.setattr("evolver.pool.run_pool", lambda *a, **k: seen.__setitem__("pool", 1))
    r = runner.invoke(app, ["run", "--backend", "stub", "--workers", "1", "--loops", "1",
                            "--project", str(tmp_path)])
    assert r.exit_code == 0, r.output
    assert seen["pool"] == 0, "--workers 1 must take the single-worker path, not the auto-sized pool"
