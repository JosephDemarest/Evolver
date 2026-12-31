"""Single-instance run-lock: a second run on the same project must REFUSE (so orphaned runs can't
stack and freeze the host), --force replaces the incumbent, and a stale lock (dead owner) self-heals
so a crash never wedges future runs."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import pytest

from evolver import runlock


def test_second_run_refuses_then_force_replaces(tmp_path):
    proj = str(tmp_path)
    # A real, alive process in its OWN session stands in for a detached "existing run" that owns the
    # project (launch.py detaches runs with start_new_session=True). Its own group is what `_kill`'s
    # killpg may reap — it must NOT be the test runner's group, or stopping it would kill pytest.
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                             start_new_session=True)
    try:
        (tmp_path / runlock._LOCK_NAME).write_text(
            json.dumps({"pid": other.pid, "started": 0.0}), encoding="utf-8")
        assert runlock.active_pid(proj) == other.pid

        with pytest.raises(RuntimeError):          # second run must refuse, not stack
            runlock.acquire(proj, force=False)

        runlock.acquire(proj, force=True)          # --force stops the incumbent and claims the lock
        assert runlock.active_pid(proj) == os.getpid()
        # the incumbent should have been killed
        for _ in range(20):
            if other.poll() is not None:
                break
            time.sleep(0.1)
        assert other.poll() is not None, "force should have killed the incumbent run"
    finally:
        try:
            other.kill()
        except Exception:
            pass
        runlock._release(proj)


def test_stale_lock_self_heals(tmp_path):
    proj = str(tmp_path)
    (tmp_path / runlock._LOCK_NAME).write_text(
        json.dumps({"pid": 999_999_999, "started": 0.0}), encoding="utf-8")  # surely-dead PID
    assert runlock.active_pid(proj) is None         # stale -> reported gone AND file cleaned
    assert not (tmp_path / runlock._LOCK_NAME).exists()

    runlock.acquire(proj)                            # succeeds despite the prior stale lock
    assert runlock.active_pid(proj) == os.getpid()
    runlock._release(proj)
    assert runlock.active_pid(proj) is None


# --- PID-reuse disambiguation (start_token) -------------------------------------------------
#
# _pid_alive() only proves the PID has SOME live process; it can't prove that process is the one
# that acquired the lock. If a previous Evolver run's PID gets reused by an unrelated OS process
# after a crash, active_pid() must not report the lock as still owned by the original run.


def test_process_start_token_differs_for_different_processes():
    """Sanity check on the underlying OS primitive: two distinct processes, spawned back to back,
    must get distinguishable tokens while both are alive. This is platform-dependent (clock-tick
    resolution on Linux, FILETIME 100ns resolution on Windows) -- if it's ever flaky here, that's
    a signal about this machine's clock resolution, not a logic bug, and should be reported as
    such."""
    p1 = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(2)"])
    try:
        time.sleep(0.2)                              # ensure a measurable gap between start times
        p2 = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(2)"])
        try:
            token1 = runlock._process_start_token(p1.pid)
            token2 = runlock._process_start_token(p2.pid)
            assert token1 is not None
            assert token2 is not None
            assert token1 != token2
        finally:
            p2.kill()
            p2.wait(timeout=5)
    finally:
        p1.kill()
        p1.wait(timeout=5)


def test_active_pid_detects_pid_reuse_via_start_token_mismatch(tmp_path, monkeypatch):
    """The core regression test: the lockfile's PID is alive, but it's NOT the process that wrote
    the lock (the OS reused the PID after the original owner crashed) -- proven by a start_token
    mismatch. active_pid() must treat this as stale, not as a legitimately active run."""
    proj = str(tmp_path)
    fake_pid = 424242
    (tmp_path / runlock._LOCK_NAME).write_text(
        json.dumps({"pid": fake_pid, "started": 0.0, "start_token": "original-owner-token"}),
        encoding="utf-8")

    monkeypatch.setattr(runlock, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(runlock, "_process_start_token", lambda pid: "different-process-token")

    assert runlock.active_pid(proj) is None          # must NOT hand the reused PID off as owner
    assert not (tmp_path / runlock._LOCK_NAME).exists()  # and must reclaim (clean up) stale lock


def test_active_pid_trusts_matching_start_token(tmp_path, monkeypatch):
    """The genuine case: the lockfile's PID is alive AND it's the same process instance that wrote
    the lock (start_token matches). active_pid() must return the PID normally -- no false-positive
    staleness just because we now also check the token."""
    proj = str(tmp_path)
    real_pid = os.getpid()
    (tmp_path / runlock._LOCK_NAME).write_text(
        json.dumps({"pid": real_pid, "started": 0.0, "start_token": "same-token"}),
        encoding="utf-8")

    monkeypatch.setattr(runlock, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(runlock, "_process_start_token", lambda pid: "same-token")

    assert runlock.active_pid(proj) == real_pid
    assert (tmp_path / runlock._LOCK_NAME).exists()  # legitimate lock -- must NOT be cleared


def test_active_pid_falls_back_gracefully_on_missing_start_token_field(tmp_path, monkeypatch):
    """Backward compatibility: a lockfile written by a not-yet-upgraded version (or written on a
    platform where the token came back None) has no "start_token" key at all. active_pid() must not
    KeyError, and must fall back to today's PID-liveness-only behavior rather than treating
    "can't verify" as "definitely stale" (which would false-block a legitimate old-format lock)."""
    proj = str(tmp_path)
    real_pid = os.getpid()
    old_format = json.dumps({"pid": real_pid, "started": 0.0})    # no start_token key at all
    (tmp_path / runlock._LOCK_NAME).write_text(old_format, encoding="utf-8")

    monkeypatch.setattr(runlock, "_pid_alive", lambda pid: True)

    assert runlock.active_pid(proj) == real_pid
    assert (tmp_path / runlock._LOCK_NAME).exists()


def test_acquire_force_does_not_kill_pid_reused_process(tmp_path, monkeypatch):
    """--force must not SIGKILL an unrelated process just because it happens to occupy a PID that
    used to belong to an Evolver run. Once active_pid() correctly identifies the PID-reuse case as
    stale, acquire(force=True) has nothing "active" to stop, so _kill must never be called."""
    proj = str(tmp_path)
    fake_pid = 424242
    (tmp_path / runlock._LOCK_NAME).write_text(
        json.dumps({"pid": fake_pid, "started": 0.0, "start_token": "original-owner-token"}),
        encoding="utf-8")

    monkeypatch.setattr(runlock, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(runlock, "_process_start_token", lambda pid: "different-process-token")

    killed = []
    monkeypatch.setattr(runlock, "_kill", lambda pid: killed.append(pid))

    try:
        runlock.acquire(proj, force=True)
        assert killed == []                          # never kills the unrelated reused-PID process
        assert runlock.active_pid(proj) == os.getpid()
    finally:
        runlock._release(proj)
