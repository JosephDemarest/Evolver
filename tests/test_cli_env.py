"""The CLI must load the SELECTED project's .env, not always ./.env.

Before the fix the @app.callback() called load_dotenv(".") unconditionally -- so `--project <dir>`
picked the right evolver.db but the WRONG .env (provider keys for that project never loaded). The
callback now resolves --project straight from argv (it runs before Typer parses the command) and
loads <project>/.env.

We drive the real callback (`_bootstrap`) directly via sys.argv: Typer's CliRunner saves/restores
os.environ around each invoke, which would mask the env mutation we're verifying."""
from __future__ import annotations

import os
import sys

from evolver import tasks as _tasks
from evolver.cli import _bootstrap, _project_from_argv

_MARKER = "EVOLVER_TEST_ENV_MARKER"
_VALUE = "from-project-dotenv"


def test_project_from_argv_parses_all_forms():
    assert _project_from_argv(["init", "--project", "/tmp/x"]) == "/tmp/x"
    assert _project_from_argv(["init", "--project=/tmp/z"]) == "/tmp/z"
    assert _project_from_argv(["ping", "-p", "say hi"]) == "."   # -p is ping's --prompt
    assert _project_from_argv(["backend", "enable", "codex", "--project", "/tmp/s"]) == "/tmp/s"
    assert _project_from_argv(["status"]) == "."            # default when unset
    assert _project_from_argv(["--project"]) == "."         # flag with no value -> default


def test_callback_loads_selected_project_env(tmp_path, monkeypatch):
    """A marker var in <project>/.env lands in os.environ when the callback runs for that project."""
    (tmp_path / ".env").write_text(f"{_MARKER}={_VALUE}\n", encoding="utf-8")
    monkeypatch.delenv(_MARKER, raising=False)
    monkeypatch.setattr(_tasks, "register_env_tasks", lambda: None)
    # The callback reads sys.argv[1:] to find --project before Typer has parsed it.
    monkeypatch.setattr(sys, "argv", ["evolver", "init", "--project", str(tmp_path)])

    _bootstrap()

    assert os.environ.get(_MARKER) == _VALUE, "callback must load <project>/.env, not ./.env"


def test_callback_ignores_unrelated_cwd_env(tmp_path, monkeypatch):
    """With --project <other>, a .env sitting in CWD must NOT be loaded (proves scoping)."""
    proj = tmp_path / "proj"
    proj.mkdir()
    other = tmp_path / "elsewhere"
    other.mkdir()
    (other / ".env").write_text(f"{_MARKER}={_VALUE}\n", encoding="utf-8")
    monkeypatch.delenv(_MARKER, raising=False)
    monkeypatch.setattr(_tasks, "register_env_tasks", lambda: None)
    monkeypatch.chdir(other)                                # CWD has the .env; the project does not
    monkeypatch.setattr(sys, "argv", ["evolver", "status", "--project", str(proj)])

    _bootstrap()

    assert _MARKER not in os.environ, "only the selected project's .env should load"


# --------------------------------------------------------------------------------------------------
# The callback must resolve --project from the ARGS CLICK ACTUALLY PARSED, not sys.argv.
#
# The tests above drive `_bootstrap()` directly with a monkeypatched sys.argv, so they exercise the
# argv-SCANNING logic but NEVER the real invocation path. That is exactly the blind spot that let the
# bug through: when the CLI is driven via Typer's CliRunner (as most of this suite does), Click invokes
# the command in-process and does NOT rewrite sys.argv to reflect the args passed to invoke(). So a
# callback that reads sys.argv[1:] sees pytest's OWN process argv (e.g. `pytest -q`), never finds
# --project, and silently falls back to loading ./.env -- leaking whatever secrets sit at the
# pytest-launch cwd into os.environ mid-session. These tests go THROUGH CliRunner and pin the fix.
#
# `evolver stop --force` is the vehicle: it fires the same @app.callback() before every command, it
# accepts --project, and with no active run it returns cheaply (no DB/baseline work). What is under
# test is the callback's .env resolution, which is command-agnostic. Note: Typer's CliRunner only
# saves/restores the keys passed via its own env= kwarg, so a var the callback loads via load_dotenv
# is still observable in os.environ after invoke() returns -- which is both how we assert here and,
# not coincidentally, the very persistence that made the real-world leak so damaging.
from typer.testing import CliRunner   # noqa: E402

from evolver import runlock           # noqa: E402
from evolver.cli import app           # noqa: E402

_CWD_VALUE = "from-cwd-dotenv-WRONG"
_PROJ_VALUE = "from-project-dotenv-RIGHT"


def _no_active_run(monkeypatch):
    """Make `evolver stop` a cheap no-op so the test only exercises the bootstrap callback."""
    monkeypatch.setattr(runlock, "active_pid", lambda project: None)


def test_clirunner_loads_project_env_not_cwd_env(tmp_path, monkeypatch):
    """Via CliRunner, `--project <proj>` must load <proj>/.env -- NOT the .env sitting in the
    process's cwd. Both carry the marker with different values, so a wrong source is visible."""
    proj = tmp_path / "proj"
    proj.mkdir()
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    (cwd / ".env").write_text(f"{_MARKER}={_CWD_VALUE}\n", encoding="utf-8")
    (proj / ".env").write_text(f"{_MARKER}={_PROJ_VALUE}\n", encoding="utf-8")
    monkeypatch.delenv(_MARKER, raising=False)
    monkeypatch.chdir(cwd)                                  # cwd has a DECOY .env
    _no_active_run(monkeypatch)

    res = CliRunner().invoke(app, ["stop", "--project", str(proj), "--force"])

    assert res.exit_code == 0, res.output
    # The callback runs before `stop`; it must load the SELECTED project's .env.
    assert os.environ.get(_MARKER) == _PROJ_VALUE, (
        f"expected {proj}/.env to load ({_PROJ_VALUE!r}); "
        f"got {os.environ.get(_MARKER)!r} -- the callback resolved the wrong .env"
    )


def test_clirunner_ignores_sys_argv_contents(tmp_path, monkeypatch):
    """Item 2: even with sys.argv monkeypatched to a realistic `pytest -q` (NO --project anywhere),
    a CliRunner invoke carrying `--project <proj>` must still load <proj>/.env. This nails that the
    fix reads Click's parsed args, not the ambient process argv -- the exact leak vector."""
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / ".env").write_text(f"{_MARKER}={_PROJ_VALUE}\n", encoding="utf-8")
    monkeypatch.delenv(_MARKER, raising=False)
    # A cwd with NO .env, and a sys.argv that looks exactly like a real pytest launch (no --project).
    empty_cwd = tmp_path / "empty"
    empty_cwd.mkdir()
    monkeypatch.chdir(empty_cwd)
    monkeypatch.setattr(sys, "argv", ["pytest", "-q", "--no-header", "tests/test_cli_env.py"])
    _no_active_run(monkeypatch)

    res = CliRunner().invoke(app, ["stop", "--project", str(proj), "--force"])

    assert res.exit_code == 0, res.output
    assert os.environ.get(_MARKER) == _PROJ_VALUE, (
        "the callback must resolve --project from the invoke() args, never from sys.argv "
        f"(sys.argv was {sys.argv!r}); got {os.environ.get(_MARKER)!r}"
    )


def test_clirunner_does_not_leak_cwd_secret_when_project_elsewhere(tmp_path, monkeypatch):
    """Item 2 (security framing): a real-looking secret in the cwd .env must NOT leak into os.environ
    when the invocation targets a DIFFERENT --project. This is the concrete failure from the field
    (real GEMINI_API_KEY / EVOLVER_DB_URL from the repo-root .env bleeding into the test session)."""
    secret_key = "EVOLVER_TEST_FAKE_API_KEY"
    proj = tmp_path / "proj"
    proj.mkdir()                                            # target project: intentionally NO .env
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    (cwd / ".env").write_text(f"{secret_key}=leaked-secret-should-not-load\n", encoding="utf-8")
    monkeypatch.delenv(secret_key, raising=False)
    monkeypatch.chdir(cwd)
    _no_active_run(monkeypatch)

    res = CliRunner().invoke(app, ["stop", "--project", str(proj), "--force"])

    assert res.exit_code == 0, res.output
    assert secret_key not in os.environ, (
        "a secret in the cwd .env must never load when --project points elsewhere "
        "(it would leak into the rest of the session)"
    )
