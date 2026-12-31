"""compute_cap is enforced (CLI worker counts can't exceed the host-protection limit), and the
single-worker run still serializes git promotion with the shared promote lock."""
from __future__ import annotations

from typer.testing import CliRunner

from evolver.cli import app
from evolver.controller import GenResult

runner = CliRunner()


def _init(tmp_path, toml: str = ""):
    if toml:
        (tmp_path / "evolver.toml").write_text(toml, encoding="utf-8")
    res = runner.invoke(app, ["init", "--project", str(tmp_path), "--task", "example_vecops"])
    assert res.exit_code == 0, res.output


def test_run_pool_clamps_workers_to_compute_cap(tmp_path, monkeypatch):
    _init(tmp_path, "[globals]\ncompute_cap = 1\n")
    seen = []
    monkeypatch.setattr("evolver.pool.drain_queue", lambda *a, **k: (seen.append(a[2]), 0)[1])
    from evolver.pool import run_pool
    run_pool(str(tmp_path), "example_vecops", n=5, workers=4)
    assert len(seen) == 1, f"compute_cap=1 must cap the pool to 1 worker thread, saw {seen}"


def test_single_worker_passes_promote_lock(tmp_path, monkeypatch):
    _init(tmp_path)
    captured = {}

    def fake_run_once(self, *, forced_backend=None, promote_lock=None, spec=None, lease_lost=None):
        captured["promote_lock"] = promote_lock
        return GenResult("rejected", "stub")

    monkeypatch.setattr("evolver.controller.Evolver.run_once", fake_run_once)
    res = runner.invoke(app, ["run", "--project", str(tmp_path), "--task", "example_vecops",
                              "--backend", "stub", "--loops", "1", "--workers", "1"])
    assert res.exit_code == 0, res.output
    assert captured.get("promote_lock") is not None, "single-worker run must pass a promote lock"
