"""Lock atomicity guarantees added by the audit fixes.

- runlock.acquire claims atomically (O_CREAT|O_EXCL), so two launches can't both pass a
  read-then-write check and start concurrently.
- runlock.active_pid reclaims a MALFORMED lock (so acquire can't spin forever on it).
- FileLock reclaims a stale lock by atomic rename (single winner), never the double-unlink that
  could delete a freshly-created lock; a live holder (open fd) is never reclaimed; and release only
  unlinks a lock that is still OURS (never a successor's after a stale-reclaim)."""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import pytest

from evolver import runlock
from evolver._lock import FileLock


# --- 3.2 runlock atomic acquire ----------------------------------------------
def test_acquire_refuses_second_holder(tmp_path, monkeypatch):
    proj = str(tmp_path)
    runlock.acquire(proj)                       # this process (real PID) holds it
    try:
        monkeypatch.setattr(os, "getpid", lambda: 4242424)  # a "second launch" with a different PID
        with pytest.raises(RuntimeError):
            runlock.acquire(proj, force=False)              # must refuse: they can't both own it
    finally:
        monkeypatch.undo()
        runlock._release(proj)


def test_acquire_is_idempotent_for_owner(tmp_path):
    proj = str(tmp_path)
    runlock.acquire(proj)
    runlock.acquire(proj)                        # same PID re-acquire: no error, single lock
    assert runlock.active_pid(proj) == os.getpid()
    runlock._release(proj)


@pytest.mark.parametrize("garbage", ["", "   ", "not json", '{"no_pid": 1}', '{"pid": "x"}'])
def test_active_pid_clears_malformed_lock(tmp_path, garbage):
    """A malformed lockfile must be RECLAIMED, not silently ignored.

    Regression guard for the hang: active_pid used to swallow the parse error and return None
    WITHOUT removing the bad file, so acquire()'s O_EXCL create looped forever. After the fix
    active_pid removes it (returns None) and a subsequent acquire() succeeds promptly.
    """
    proj = str(tmp_path)
    lock = tmp_path / runlock._LOCK_NAME
    lock.write_text(garbage, encoding="utf-8")

    assert runlock.active_pid(proj) is None        # unparseable -> treated as reclaimable
    assert not lock.exists(), "malformed lock must be removed so acquire can't hang"

    # Bound the acquire: if a regression reintroduces the spin, the worker thread never finishes and
    # we fail fast here instead of hanging the whole suite.
    done = threading.Event()

    def _try():
        runlock.acquire(proj)
        done.set()

    t = threading.Thread(target=_try, daemon=True)
    t.start()
    assert done.wait(timeout=5.0), "acquire() hung on a malformed lock (the bug is back)"
    assert runlock.active_pid(proj) == os.getpid()
    runlock._release(proj)


# --- 3.3 FileLock stale reclamation ------------------------------------------
def test_filelock_acquires_and_releases(tmp_path):
    p = str(tmp_path / "promote.lock")
    with FileLock(p, timeout=2):
        assert Path(p).exists()
    assert not Path(p).exists()


def test_filelock_reclaims_stale(tmp_path):
    p = tmp_path / "promote.lock"
    p.write_text("999999", encoding="utf-8")     # leftover from a crashed holder (no open handle)
    old = time.time() - 10_000
    os.utime(p, (old, old))
    with FileLock(str(p), timeout=2, stale_s=120):   # age >> stale_s -> reclaimed
        assert p.exists()
    assert not p.exists()


def test_filelock_times_out_on_fresh_held_lock(tmp_path):
    p = str(tmp_path / "promote.lock")
    held = FileLock(p, timeout=0.4, stale_s=120)
    held.__enter__()                              # a live holder keeps the fd open
    try:
        with pytest.raises(TimeoutError):
            FileLock(p, timeout=0.4, stale_s=120).__enter__()
    finally:
        held.__exit__()


def test_filelock_exit_does_not_delete_stolen_lock(tmp_path):
    """Release must not clobber a SUCCESSOR's lock.

    Scenario the fix addresses: A acquires; after stale_s, a second worker B reclaims the lock and
    writes its own token (legal on POSIX -- rename succeeds despite A's open fd). When A later
    exits, an unconditional unlink would delete B's lock and break mutual exclusion. We simulate the
    steal portably by overwriting the lock's contents with B's token, then assert A.__exit__ leaves
    B's lock intact."""
    p = tmp_path / "promote.lock"
    a = FileLock(str(p), timeout=2, stale_s=120)
    a.__enter__()
    assert p.exists()
    a_token = a._token

    # B "steals" the path: a fresh lock file carrying B's token (what a successful reclaim+create
    # would leave behind). Different content => no longer A's.
    b_token = f"{os.getpid()}:successor"
    assert b_token != a_token
    p.write_text(b_token, encoding="utf-8")

    a.__exit__()                                   # A releases -- must NOT touch B's lock

    assert p.exists(), "A.__exit__ deleted the successor's lock (steal-on-exit regression)"
    assert p.read_text(encoding="utf-8") == b_token, "the lock must still belong to B"
    p.unlink()                                     # clean up B's simulated lock
