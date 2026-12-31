"""`evolver stop` used to kill the active run immediately with no confirmation prompt and no bypass
flag -- inconsistent with `run`/`creds install`'s existing `--force` convention in this same CLI for
"skip the safety check and proceed." A slipped finger on `evolver stop` (wrong --project, wrong
terminal tab) could kill a long multi-hour swarm with zero chance to back out.

Fix: prompt for confirmation before killing, with `--force`/`-f` to bypass for scripted use. The
active_pid() check happens BEFORE the prompt so "nothing to stop" never blocks on stdin."""
from __future__ import annotations

from typer.testing import CliRunner

from evolver import runlock
from evolver.cli import app

runner = CliRunner()


def test_stop_with_no_active_run_does_not_prompt(tmp_path, monkeypatch):
    # No lockfile written under tmp_path -> runlock.active_pid() genuinely returns None (real call,
    # not mocked here) -- but we still spy on confirm/stop to PROVE neither was ever reached, rather
    # than merely inferring it from the exit code / output.
    calls = {"confirm": 0, "stop": 0}
    monkeypatch.setattr("typer.confirm", lambda *a, **k: calls.__setitem__("confirm", calls["confirm"] + 1))
    monkeypatch.setattr(runlock, "stop", lambda *a, **k: calls.__setitem__("stop", calls["stop"] + 1))

    res = runner.invoke(app, ["stop", "--project", str(tmp_path)])

    assert res.exit_code == 0, res.output
    assert "no active run" in res.output
    assert calls["confirm"] == 0, "no active run must short-circuit BEFORE any confirmation prompt"
    assert calls["stop"] == 0, "no active run must short-circuit BEFORE calling runlock.stop"


def test_stop_prompts_and_aborts_on_no(tmp_path, monkeypatch):
    monkeypatch.setattr(runlock, "active_pid", lambda project: 12345)
    stopped = []
    monkeypatch.setattr(runlock, "stop", lambda project: stopped.append(project) or 12345)

    res = runner.invoke(app, ["stop", "--project", str(tmp_path)], input="n\n")

    assert res.exit_code == 0, res.output
    assert "abort" in res.output.lower()
    assert stopped == [], "answering 'n' must never call runlock.stop"


def test_stop_prompts_and_proceeds_on_yes(tmp_path, monkeypatch):
    monkeypatch.setattr(runlock, "active_pid", lambda project: 12345)
    stopped = []
    monkeypatch.setattr(runlock, "stop", lambda project: stopped.append(project) or 12345)

    res = runner.invoke(app, ["stop", "--project", str(tmp_path)], input="y\n")

    assert res.exit_code == 0, res.output
    assert "stopped" in res.output.lower()
    assert stopped == [str(tmp_path)], "answering 'y' must call runlock.stop exactly once"


def test_stop_force_skips_prompt(tmp_path, monkeypatch):
    monkeypatch.setattr(runlock, "active_pid", lambda project: 12345)
    stopped = []
    monkeypatch.setattr(runlock, "stop", lambda project: stopped.append(project) or 12345)

    # Deliberately NO `input=` kwarg: if the code path ever touched stdin for a prompt, CliRunner
    # would raise (empty stdin) rather than silently succeed -- this is what proves --force truly
    # never blocks on a TTY, not just that the command happened to exit 0.
    res = runner.invoke(app, ["stop", "--project", str(tmp_path), "--force"])

    assert res.exit_code == 0, res.output
    assert stopped == [str(tmp_path)], "--force must call runlock.stop directly, without prompting"


def test_stop_force_short_flag_works(tmp_path, monkeypatch):
    monkeypatch.setattr(runlock, "active_pid", lambda project: 12345)
    stopped = []
    monkeypatch.setattr(runlock, "stop", lambda project: stopped.append(project) or 12345)

    res = runner.invoke(app, ["stop", "--project", str(tmp_path), "-f"])

    assert res.exit_code == 0, res.output
    assert stopped == [str(tmp_path)], "-f must behave identically to --force"
