"""The host-freeze memory governor must not let a herd of starved workers allocate at once: forced
admission past the wait cap is serialized + staggered (one worker at a time)."""
from __future__ import annotations

import threading
import time

import pytest

from evolver import sandbox

# The governor is cross-platform: `_system_free_gb` reads free RAM on Linux (/proc/meminfo + cgroup)
# and Windows alike, and the admission logic these tests drive (via a monkeypatched `_system_free_gb`)
# is platform-neutral — so this runs on every host (the host-freeze guard for Linux/AWS too).


def test_forced_admission_is_serialized(monkeypatch):
    monkeypatch.setenv("EVOLVER_MIN_FREE_GB", "8")        # floor we can never meet (starved)
    monkeypatch.setenv("EVOLVER_MEM_LIMIT_GB", "1")       # per-candidate reserve
    monkeypatch.setattr(sandbox, "_system_free_gb", lambda: 0.0)   # permanently pinned
    monkeypatch.setattr(sandbox, "_MEM_WAIT_MAX_S", 0.0)           # go straight to forced admission
    monkeypatch.setattr(sandbox, "_MEM_FALLBACK_STAGGER_S", 0.3)
    monkeypatch.setattr(sandbox, "_MEM_RESERVED_GB", 0.0)

    n, got = 4, []
    t0 = time.monotonic()
    threads = [threading.Thread(target=lambda: got.append(sandbox._acquire_mem_slot()))
               for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=20)
    elapsed = time.monotonic() - t0

    assert len(got) == n and all(g == 1.0 for g in got)   # all admitted — no deadlock
    assert elapsed >= 2.5 * 0.3, f"forced admissions ran in parallel ({elapsed:.2f}s), not serialized"

    for _ in range(n):
        sandbox._release_mem_slot(1.0)
    assert sandbox._MEM_RESERVED_GB == pytest.approx(0.0, abs=1e-6)
