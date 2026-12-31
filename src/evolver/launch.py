"""Portable detached launch — the engine behind `evolver up`.

Starts `evolver run` as a fully detached background process that survives the launching shell / SSH
session, on Windows and POSIX alike, after auto-sizing the host. Stop it with `evolver stop` (the
single-instance lock + process-tree kill in runlock.py).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from . import resources
from .tasks import get_task


def launch_detached(project: str, *, task: str, loops: int, workers: int | None = None,
                    agents: str | None = None, backend: str | None = None, force: bool = True,
                    systemd: bool = False, log_path: str | None = None) -> tuple[int, Path]:
    """Auto-size, then spawn a detached `python -m evolver run` that logs to a file. Returns
    (child_pid, log_path).

    The child re-acquires the run-lock itself (`evolver run --force`), so a stale/orphaned run is
    cleanly REPLACED rather than stacked. The sizing is passed through the child's environment so its
    sandbox governor / per-candidate cap / BLAS pinning are in force before any candidate spawns;
    explicit EVOLVER_* values already in the environment still win (setdefault).
    """
    # Resolve to ABSOLUTE up front: we pass str(proj) for BOTH --project and the child's cwd. With a
    # relative path that doubles -- the child cd's into <rel> then resolves --project <rel> from there,
    # landing on <rel>/<rel>. An absolute path is cwd-independent, so both uses stay correct.
    proj = Path(project).resolve()
    runs = proj / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    log = Path(log_path) if log_path else runs / "up.log"

    sz = resources.autosize(timed=get_task(task).is_timed)
    env = dict(os.environ)
    for key, val in resources.as_env(sz).items():
        env.setdefault(key, val)
    n_workers = workers if (workers and workers > 0) else sz.workers

    cmd = [sys.executable, "-m", "evolver", "run", "--project", str(proj),
           "--task", task, "--loops", str(loops), "--workers", str(n_workers)]
    if force:
        cmd.append("--force")
    if agents:
        cmd += ["--agents", agents]
    elif backend:
        cmd += ["--backend", backend]

    # POSIX: optionally wrap in a systemd-run scope so the cgroup enforces a hard host-level memory
    # ceiling on top of the governor (belt-and-suspenders). No-op where systemd-run is unavailable.
    if systemd and os.name != "nt" and shutil.which("systemd-run") and sz.total_mem_limit_gb > 0:
        cap_g = max(1, int(sz.total_mem_limit_gb) + 1)
        cmd = ["systemd-run", "--user", "--scope", "-p", f"MemoryMax={cap_g}G"] + cmd

    logf = open(log, "a", encoding="utf-8")
    logf.write(f"\n==== evolver up: {task} x{loops}, {n_workers} workers "
               f"(per-cand {sz.mem_limit_gb:g}GB, keep {sz.min_free_gb:g}GB free) ====\n")
    logf.flush()
    kwargs: dict = dict(cwd=str(proj), stdin=subprocess.DEVNULL, stdout=logf,
                        stderr=subprocess.STDOUT, close_fds=True, env=env)
    if os.name == "nt":
        kwargs["creationflags"] = (subprocess.DETACHED_PROCESS         # survive the parent console
                                   | subprocess.CREATE_NEW_PROCESS_GROUP
                                   | subprocess.CREATE_NO_WINDOW)
    else:
        kwargs["start_new_session"] = True                            # setsid: survive SSH/terminal close
    proc = subprocess.Popen(cmd, **kwargs)
    return proc.pid, log
