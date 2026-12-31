"""`evolver ping` must be fully gated: honor the kill-switch, skip disabled backends, and meter
every probe through the ledger (it used to be an untracked, uncapped spend path)."""
from __future__ import annotations

from typer.testing import CliRunner

from evolver.cli import app
from evolver.store import Store

runner = CliRunner()


def _init(tmp_path):
    res = runner.invoke(app, ["init", "--project", str(tmp_path), "--task", "example_vecops"])
    assert res.exit_code == 0, res.output


def test_ping_refuses_when_kill_switch_on(tmp_path):
    _init(tmp_path)
    st = Store(tmp_path / "evolver.db")
    st.set_config("kill_switch", "on")
    st.close()
    res = runner.invoke(app, ["ping", "stub", "--project", str(tmp_path)])
    assert res.exit_code != 0
    assert "kill" in res.output.lower()


def test_ping_meters_through_ledger(tmp_path):
    _init(tmp_path)
    res = runner.invoke(app, ["ping", "stub", "--project", str(tmp_path)])
    assert res.exit_code == 0, res.output
    st = Store(tmp_path / "evolver.db")
    n = st.conn.execute(
        "SELECT COUNT(*) n FROM ledger WHERE backend='stub' AND phase='committed'").fetchone()["n"]
    st.close()
    assert n >= 1, "ping must record spend in the ledger, not bypass it"


def test_ping_skips_disabled_backend(tmp_path):
    _init(tmp_path)
    res = runner.invoke(app, ["ping", "claude_api", "--project", str(tmp_path)])
    assert res.exit_code == 0, res.output
    assert "disabled" in res.output.lower()
