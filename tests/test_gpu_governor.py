"""The GPU concurrency cap must fail CLOSED: unlike the RAM governor's staggered forced-admission
fallback, a candidate that cannot get a GPU slot within the bounded wait is REJECTED, never force-
admitted. GPU OOM is harder to recover from than host RAM thrashing, so there is no fallback path
here."""
from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from evolver import sandbox
from evolver.tasks import example_vecops


def test_gpu_slot_acquired_and_second_concurrent_acquire_fails_closed(monkeypatch):
    monkeypatch.setenv("EVOLVER_GPU_MAX_CONCURRENT", "1")
    monkeypatch.setattr(sandbox, "_GPU_INFLIGHT", 0)
    monkeypatch.setattr(sandbox, "_GPU_WAIT_MAX_S", 0.3)  # shortened bound; don't wait the real default

    held1 = sandbox._acquire_gpu_slot(True)
    assert held1 is True  # first acquire succeeds

    t0 = time.monotonic()
    held2 = sandbox._acquire_gpu_slot(True)
    elapsed = time.monotonic() - t0

    assert held2 is False  # fail CLOSED: no force-admit past the cap
    assert elapsed < 5.0, f"acquire should respect the shortened wait bound, took {elapsed:.2f}s"
    # The counter must reflect exactly ONE holder — the failed acquire did not sneak in.
    assert sandbox._GPU_INFLIGHT == 1

    sandbox._release_gpu_slot(held1)


def test_gpu_slot_released_and_reacquired(monkeypatch):
    monkeypatch.setenv("EVOLVER_GPU_MAX_CONCURRENT", "1")
    monkeypatch.setattr(sandbox, "_GPU_INFLIGHT", 0)
    monkeypatch.setattr(sandbox, "_GPU_WAIT_MAX_S", 0.3)

    held1 = sandbox._acquire_gpu_slot(True)
    assert held1 is True

    sandbox._release_gpu_slot(held1)
    assert sandbox._GPU_INFLIGHT == 0  # genuinely freed, not leaked

    held2 = sandbox._acquire_gpu_slot(True)
    assert held2 is True  # a fresh acquire succeeds now that the slot is free

    sandbox._release_gpu_slot(held2)
    assert sandbox._GPU_INFLIGHT == 0


@pytest.mark.parametrize("env_value", [None, "0"])
def test_no_cap_configured_is_a_safe_noop(monkeypatch, env_value):
    if env_value is None:
        monkeypatch.delenv("EVOLVER_GPU_MAX_CONCURRENT", raising=False)
    else:
        monkeypatch.setenv("EVOLVER_GPU_MAX_CONCURRENT", env_value)
    monkeypatch.setattr(sandbox, "_GPU_INFLIGHT", 0)

    t0 = time.monotonic()
    held = sandbox._acquire_gpu_slot(True)
    elapsed = time.monotonic() - t0

    assert held is False          # nothing held (no cap => no accounting)
    assert elapsed < 1.0          # returns immediately, no bounded wait engaged
    assert sandbox._GPU_INFLIGHT == 0   # no-op: uncapped mode does not touch the counter

    sandbox._release_gpu_slot(held)     # safe no-op
    assert sandbox._GPU_INFLIGHT == 0


def test_wants_gpu_false_is_always_a_noop_even_when_capped(monkeypatch):
    """A candidate that never requested the GPU must not consume a slot, regardless of the cap."""
    monkeypatch.setenv("EVOLVER_GPU_MAX_CONCURRENT", "1")
    monkeypatch.setattr(sandbox, "_GPU_INFLIGHT", 0)
    monkeypatch.setattr(sandbox, "_GPU_WAIT_MAX_S", 0.3)

    held = sandbox._acquire_gpu_slot(False)
    assert held is False
    assert sandbox._GPU_INFLIGHT == 0

    sandbox._release_gpu_slot(held)
    assert sandbox._GPU_INFLIGHT == 0


def test_forced_admission_never_happens_under_sustained_contention(monkeypatch):
    """Fan out MORE concurrent acquirers than the cap allows and confirm the inflight counter never
    exceeds the cap at any point — i.e. the fail-closed rejects are real rejections, not a race that
    quietly over-admits. This is the test that actually proves no force-admit occurs (not just that
    a single acquire eventually times out)."""
    monkeypatch.setenv("EVOLVER_GPU_MAX_CONCURRENT", "2")
    monkeypatch.setattr(sandbox, "_GPU_INFLIGHT", 0)
    monkeypatch.setattr(sandbox, "_GPU_WAIT_MAX_S", 0.5)

    n = 8
    results: list[bool] = []
    lock = threading.Lock()
    max_seen = [0]

    def worker():
        got = sandbox._acquire_gpu_slot(True)
        with lock:
            results.append(got)
            max_seen[0] = max(max_seen[0], sandbox._GPU_INFLIGHT)
        if got:
            time.sleep(0.2)  # hold the slot briefly so contention is real
            sandbox._release_gpu_slot(got)

    threads = [threading.Thread(target=worker) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert len(results) == n
    assert max_seen[0] <= 2, f"inflight counter exceeded the cap: saw {max_seen[0]}"
    assert sandbox._GPU_INFLIGHT == 0  # all released, nothing leaked
    # With only 2 slots and 8 contenders holding briefly, at least one must have been rejected.
    assert results.count(False) >= 1, "expected at least one fail-closed rejection under contention"


# --- end-to-end wiring: the real _exec_harness call site, not just the standalone functions -------
# `EVOLVER_SANDBOX_GPUS=all` makes `_gpu_args()` return a non-empty list deterministically (no real
# GPU/nvidia-smi needed, since "all" skips the auto-detect probe), so `wants_gpu` is True through the
# genuine `run_harness` -> `_exec_harness` path — proving the admission gate is actually wired at the
# call site described in the brief, not merely that the helper functions work in isolation.

def _write_solution(tmp_path: Path, src: str) -> str:
    p = tmp_path / "solution.py"
    p.write_text(src, encoding="utf-8")
    return str(p)


def test_exec_harness_rejects_candidate_when_gpu_cap_saturated(tmp_path, monkeypatch):
    """Saturate the one available GPU slot from OUTSIDE run_harness, then call run_harness with
    EVOLVER_SANDBOX_GPUS=all (so it wants a GPU slot too) and a short wait bound: the real
    _exec_harness call site must return ok:False (fail closed), and must NEVER have spawned the
    candidate subprocess for it to reach that verdict."""
    monkeypatch.setenv("EVOLVER_SANDBOX_GPUS", "all")
    monkeypatch.setenv("EVOLVER_GPU_MAX_CONCURRENT", "1")
    monkeypatch.setattr(sandbox, "_GPU_INFLIGHT", 0)
    monkeypatch.setattr(sandbox, "_GPU_WAIT_MAX_S", 0.3)

    held = sandbox._acquire_gpu_slot(True)  # occupy the only slot, simulating another in-flight candidate
    assert held is True
    try:
        sol = _write_solution(tmp_path, example_vecops.VARIANT_FAST)
        res = sandbox.run_harness(sol, "example_vecops", seed=100, reps=5, mode="both")
        assert res.get("ok") is False, f"GPU-saturated run must be rejected via run_harness, got {res}"
        assert "gpu" in (res.get("error") or "").lower()
        # The counter must show ONLY the pre-held slot — the rejected candidate never incremented it,
        # confirming _exec_harness released (or never held) a slot it was refused.
        assert sandbox._GPU_INFLIGHT == 1
    finally:
        sandbox._release_gpu_slot(held)
    assert sandbox._GPU_INFLIGHT == 0


def test_exec_harness_succeeds_when_gpu_slot_available(tmp_path, monkeypatch):
    """Same GPU-wanting path as above, but with a free slot: run_harness must succeed normally and
    the slot must be released afterward (not leaked by the real call-site wiring)."""
    monkeypatch.setenv("EVOLVER_SANDBOX_GPUS", "all")
    monkeypatch.setenv("EVOLVER_GPU_MAX_CONCURRENT", "1")
    monkeypatch.setattr(sandbox, "_GPU_INFLIGHT", 0)
    monkeypatch.setattr(sandbox, "_GPU_WAIT_MAX_S", 0.3)

    sol = _write_solution(tmp_path, example_vecops.VARIANT_FAST)
    res = sandbox.run_harness(sol, "example_vecops", seed=100, reps=5, mode="both")
    assert res.get("ok") is True, f"GPU-wanting run with a free slot must succeed, got {res}"
    assert sandbox._GPU_INFLIGHT == 0, "the slot must be released after the run, not leaked"
