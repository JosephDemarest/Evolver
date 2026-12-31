"""Detached launch must resolve a relative --project to an ABSOLUTE path.

Before the fix launch_detached passed the relative path as --project AND set cwd to it, so the child
(which cd's into cwd, then resolves --project from there) landed on <rel>/<rel>. Now the project is
resolved up front, so both --project and cwd are absolute and cwd-independent."""
from __future__ import annotations

from pathlib import Path

from evolver import launch


class _FakePopen:
    """Capture the argv + kwargs a real Popen would have received; never spawn anything."""
    last_cmd: list[str] | None = None
    last_kwargs: dict | None = None

    def __init__(self, cmd, **kwargs):
        type(self).last_cmd = list(cmd)
        type(self).last_kwargs = dict(kwargs)
        self.pid = 4242

    # launch_detached doesn't wait/communicate; nothing else is needed.


def _project_arg(cmd: list[str]) -> str:
    i = cmd.index("--project")
    return cmd[i + 1]


def test_relative_project_resolved_absolute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)                       # so the relative "proj" resolves under tmp
    monkeypatch.setattr(launch.subprocess, "Popen", _FakePopen)

    pid, log = launch.launch_detached("proj", task="example_vecops", loops=3, workers=2)
    assert pid == 4242

    proj_arg = _project_arg(_FakePopen.last_cmd)
    cwd = _FakePopen.last_kwargs["cwd"]
    expected = str((tmp_path / "proj").resolve())

    assert Path(proj_arg).is_absolute(), f"--project must be absolute, got {proj_arg!r}"
    assert Path(cwd).is_absolute(), f"cwd must be absolute, got {cwd!r}"
    assert proj_arg == expected
    assert cwd == expected
    # The doubling bug would have produced .../proj/proj somewhere -- guard against it explicitly.
    assert not proj_arg.replace("\\", "/").endswith("proj/proj")
    assert not cwd.replace("\\", "/").endswith("proj/proj")


def test_absolute_project_passed_through(tmp_path, monkeypatch):
    """An already-absolute project is forwarded unchanged (resolve() is idempotent)."""
    monkeypatch.setattr(launch.subprocess, "Popen", _FakePopen)
    abs_proj = tmp_path / "work"

    launch.launch_detached(str(abs_proj), task="example_vecops", loops=1)

    proj_arg = _project_arg(_FakePopen.last_cmd)
    assert proj_arg == str(abs_proj.resolve())
    assert _FakePopen.last_kwargs["cwd"] == str(abs_proj.resolve())
