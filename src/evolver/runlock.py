"""Single-instance guard for `evolver run`.

Repeatedly launching *detached* runs (especially when a previous one didn't die cleanly) stacks
orphaned swarms whose memory budgets SUM past RAM and freeze the host — the actual cause of the
overnight freezes. One PID lockfile per project makes a second run refuse by default (or `--force`
replace it), and `evolver stop` reaps the whole tree. Stale locks (owner PID gone) self-heal, so a
crash never wedges future runs.
"""
from __future__ import annotations

import atexit
import ctypes
import json
import os
import signal
import socket
import subprocess
import time
from pathlib import Path

_LOCK_NAME = ".evolver_run.lock"


def _lockfile(project: str) -> Path:
    return Path(project) / _LOCK_NAME


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = k32.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = k32.GetExitCodeProcess(handle, ctypes.byref(code))
        k32.CloseHandle(handle)
        return bool(ok) and code.value == 259          # STILL_ACTIVE
    except Exception:
        return False


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", ctypes.c_ulong), ("dwHighDateTime", ctypes.c_ulong)]


def _process_start_token(pid: int) -> str | None:
    """An OS-sourced identity token for "this specific process instance at this PID" -- NOT just
    the bare PID, which the OS is free to recycle onto an unrelated process once the original one
    exits. Comparing this alongside the PID is how active_pid() tells "our run is still alive" apart
    from "some other process now happens to have that PID." Returns None when we can't determine it
    (unsupported platform, or the process exited in the narrow race between the liveness check and
    this read) -- callers must treat None as "can't verify," not as a verified mismatch."""
    if os.name != "nt":
        try:
            # /proc/<pid>/stat field 22 (starttime, clock ticks since boot) -- process-lifetime
            # scoped and monotonic, so it can't collide across a PID-reuse boundary the way
            # wall-clock time could. See `man proc` (5) for the field layout.
            with open(f"/proc/{pid}/stat", encoding="utf-8") as fh:
                stat = fh.read()
            # comm (field 2) is parenthesized and may itself contain spaces/parens, so split on
            # the LAST ')' and index the remaining whitespace-separated fields from there.
            fields = stat[stat.rfind(")") + 1:].split()
            starttime = fields[19]                  # field 22 overall = index 19 after the split
            return f"linux:{starttime}"
        except Exception:
            return None
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = k32.OpenProcess(0x1000, False, pid)    # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return None
        creation, exit_t, kernel_t, user_t = _FILETIME(), _FILETIME(), _FILETIME(), _FILETIME()
        ok = k32.GetProcessTimes(handle, ctypes.byref(creation), ctypes.byref(exit_t),
                                  ctypes.byref(kernel_t), ctypes.byref(user_t))
        k32.CloseHandle(handle)
        if not ok:
            return None
        ticks = (creation.dwHighDateTime << 32) | creation.dwLowDateTime
        return f"win:{ticks}"
    except Exception:
        return None


def active_pid(project: str) -> int | None:
    """PID of a live run owning this project, or None. Clears a stale lockfile as a side effect."""
    f = _lockfile(project)
    if not f.exists():
        return None            # the common "no lock" case -- nothing to parse or reclaim
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
        pid = int(data["pid"])
    except Exception:
        # Malformed lock (empty/garbage/missing pid, or a partial write from a crash mid-acquire):
        # we can't identify an owner, so treat it like a dead owner and RECLAIM it. Without this,
        # acquire()'s O_EXCL create would spin forever -- FileExistsError, then active_pid keeps
        # returning None without ever clearing the file. Reclaiming lets the next create win.
        try:
            f.unlink()
        except OSError:
            pass
        return None
    if _pid_alive(pid):
        # Liveness alone only proves SOME process currently has this PID -- not that it's the
        # same process instance that acquired the lock. The OS is free to recycle a PID onto an
        # unrelated process once the original one exits, which would otherwise make active_pid()
        # falsely report that unrelated process as "our" still-running owner. Cross-check the
        # start_token the owner recorded at acquire() time against a fresh read of whatever's at
        # that PID right now.
        recorded_token = data.get("start_token")
        if recorded_token is not None:
            current_token = _process_start_token(pid)
            # `current_token is None` means we couldn't verify (unsupported platform, or the
            # process exited in the race between the liveness check above and this read) -- NOT
            # proof of a mismatch, so we must not treat it as stale. Only an actual, resolved
            # mismatch counts.
            if current_token is not None and current_token != recorded_token:
                try:            # PID reused by an unrelated process -- reclaim like "owner gone"
                    f.unlink()
                except OSError:
                    pass
                return None
        # else: old-format lockfile (no start_token key) -- fall back to today's PID-only behavior.
        return pid
    try:                       # stale (owner gone) -- clean it so future runs aren't wedged
        f.unlink()
    except OSError:
        pass
    return None


def _kill(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
        return
    try:
        pgid = os.getpgid(pid)
        # Reap the whole process group ONLY when the target leads its own group — i.e. a detached run
        # (launch.py starts runs with start_new_session=True). If it shares OUR group (a foreground run,
        # or a child in tests), killpg would SIGKILL the caller too (on Linux it would take down the
        # very shell that invoked `evolver stop`), so kill just that pid instead.
        if pgid != os.getpgrp():
            os.killpg(pgid, signal.SIGKILL)
        else:
            os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except Exception:
        try:
            os.kill(pid, signal.SIGKILL)
        except Exception:
            pass


def stop(project: str) -> int | None:
    """Kill the active run (whole tree) and clear the lock. Returns the PID killed, or None."""
    pid = active_pid(project)
    if pid:
        _kill(pid)
    try:
        _lockfile(project).unlink()
    except OSError:
        pass
    return pid


def acquire(project: str, *, force: bool = False) -> None:
    """Claim the run-lock for this process. Raises RuntimeError if a live run already owns the
    project, unless force=True (which stops that run first).

    The claim is ATOMIC: we create the lockfile with O_CREAT|O_EXCL, so two simultaneous launches
    can't both pass a read-then-write check and start concurrently — exactly one create wins."""
    f = _lockfile(project)
    f.parent.mkdir(parents=True, exist_ok=True)
    my_pid = os.getpid()
    try:
        host = socket.gethostname()                # cheap; helps a human debug a stale lockfile
    except Exception:
        host = None
    payload = json.dumps({
        "pid": my_pid,
        "started": time.time(),
        # None on platforms _process_start_token() doesn't support (e.g. macOS) -- active_pid()
        # treats a None/missing start_token as "can't verify" and falls back to PID-liveness only.
        "start_token": _process_start_token(my_pid),
        "host": host,
    }).encode("utf-8")
    while True:
        try:
            fd = os.open(str(f), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            owner = active_pid(project)        # reads the PID; clears the file if the owner is dead
            if owner == os.getpid():
                return                          # we already hold it (idempotent)
            if owner is not None:
                if not force:
                    raise RuntimeError(
                        f"a run is already active on this project (PID {owner}). Stop it with "
                        f'`evolver stop --project "{project}"`, or pass --force to replace it.')
                stop(project)                   # kill the incumbent + clear the lock, then retry
            continue                            # stale cleared (or forced) -> retry the atomic create
        else:
            try:
                os.write(fd, payload)
            finally:
                os.close(fd)
            atexit.register(_release, project)
            return


def _release(project: str) -> None:
    """Remove our lockfile — only if we still own it, so we never clobber a successor."""
    try:
        data = json.loads(_lockfile(project).read_text(encoding="utf-8"))
        if int(data.get("pid", -1)) == os.getpid():
            _lockfile(project).unlink()
    except Exception:
        pass
