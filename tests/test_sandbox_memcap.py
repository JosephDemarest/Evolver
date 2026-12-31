"""The sandbox must cap a candidate subprocess's memory so a runaway model (e.g. an
O(n^2) kernel on 250k rows) fails with a clean MemoryError instead of thrashing the host
into a hard freeze. Windows-only: the cap is a Job Object with a per-process commit limit.
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time

import pytest

from evolver import sandbox

_WIN_ONLY = pytest.mark.skipif(os.name != "nt", reason="Job Object per-process cap is Windows-only")
_POSIX_ONLY = pytest.mark.skipif(os.name == "nt", reason="RLIMIT_AS per-candidate cap is POSIX-only")

# child sleeps briefly so the parent assigns the Job Object BEFORE the big allocation —
# mirrors the real harness, where the candidate allocates seconds after spawn (after imports
# + a ~1GB parquet load).
_HOG = "import time; time.sleep(1); a = bytearray(900 * 1024 * 1024); print(len(a))"
_SMALL = "import time; time.sleep(1); a = bytearray(64 * 1024 * 1024); print('ok')"


def _run_under_cap(code: str, cap_bytes: int) -> int:
    job = sandbox._win_make_job(cap_bytes)
    assert job, "failed to create Job Object"
    p = subprocess.Popen([sys.executable, "-c", code],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert sandbox._win_assign(job, p.pid), "failed to assign process to job"
    p.communicate(timeout=30)
    sandbox._win_close(job)
    return p.returncode


@_WIN_ONLY
def test_cap_kills_memory_hog():
    # 900 MB allocation under a 512 MB cap must fail (non-zero exit).
    assert _run_under_cap(_HOG, 512 * 1024 * 1024) != 0


@_WIN_ONLY
def test_cap_allows_small_alloc():
    # 64 MB allocation under a 512 MB cap must succeed.
    assert _run_under_cap(_SMALL, 512 * 1024 * 1024) == 0


def test_governor_blocks_when_low_then_releases(monkeypatch):
    """The system-memory governor must BLOCK a candidate spawn while free RAM is below the floor,
    and let it through once RAM recovers. This is the whole-machine freeze guard — proven here by
    driving `_system_free_gb` rather than really exhausting RAM."""
    monkeypatch.setenv("EVOLVER_MIN_FREE_GB", "8")
    monkeypatch.setenv("EVOLVER_MEM_LIMIT_GB", "4")    # -> reserves 4 GB per admitted candidate
    monkeypatch.setattr(sandbox, "_MEM_RESERVED_GB", 0.0, raising=False)
    free = {"gb": 2.0}                                  # start BELOW the 8 GB floor
    monkeypatch.setattr(sandbox, "_system_free_gb", lambda: free["gb"])

    out: dict = {}
    t = threading.Thread(target=lambda: out.__setitem__("reserved", sandbox._acquire_mem_slot()),
                         daemon=True)
    t.start()
    time.sleep(1.5)
    assert t.is_alive(), "governor must BLOCK while free RAM is below the floor"

    free["gb"] = 32.0                                   # RAM frees up
    t.join(timeout=4)
    assert not t.is_alive(), "governor must release once RAM recovers"
    assert out["reserved"] == 4.0
    sandbox._release_mem_slot(out["reserved"])


def test_governor_reservation_caps_concurrency(monkeypatch):
    """With 20 GB free and an 8 GB floor reserving 4 GB each, at most 3 candidates admit
    (20 - 3*4 = 8 == floor); the 4th must block — proving reservation accounting prevents a
    thundering herd from all clearing the check before any has allocated."""
    monkeypatch.setenv("EVOLVER_MIN_FREE_GB", "8")
    monkeypatch.setenv("EVOLVER_MEM_LIMIT_GB", "4")
    monkeypatch.setattr(sandbox, "_MEM_RESERVED_GB", 0.0, raising=False)
    monkeypatch.setattr(sandbox, "_system_free_gb", lambda: 20.0)
    # 3 admits without blocking (20-0, 20-4, 20-8 all >= 8); reserved -> 12
    for _ in range(3):
        assert sandbox._acquire_mem_slot() == 4.0
    # 4th would need 20-12=8 >= 8 -> still admits (== floor); 5th (20-16=4) must block
    assert sandbox._acquire_mem_slot() == 4.0           # reserved -> 16
    blocked = {"done": False}
    t = threading.Thread(target=lambda: blocked.__setitem__("done", sandbox._acquire_mem_slot()),
                         daemon=True)
    t.start()
    time.sleep(1.0)
    assert t.is_alive(), "5th candidate must block: 20 - 16 reserved = 4 < 8 floor"
    # free a slot -> the blocked one proceeds
    sandbox._release_mem_slot(4.0)                       # reserved -> 12, now 20-12=8 >= 8
    t.join(timeout=3)
    assert not t.is_alive()
    sandbox._MEM_RESERVED_GB = 0.0


def test_posix_rlimit_preexec_off_cases(monkeypatch):
    """The per-candidate RLIMIT preexec is None when it shouldn't apply: no cap, or docker isolation
    (which uses --memory instead). Runs everywhere (on Windows it's always None — Job Objects cover it)."""
    monkeypatch.delenv("EVOLVER_MEM_LIMIT_GB", raising=False)
    assert sandbox._posix_rlimit_preexec() is None              # no cap configured -> off
    monkeypatch.setenv("EVOLVER_MEM_LIMIT_GB", "4")
    monkeypatch.setenv("EVOLVER_SANDBOX", "docker")
    assert sandbox._posix_rlimit_preexec() is None              # docker mode caps via --memory


@_POSIX_ONLY
def test_posix_rlimit_caps_candidate(monkeypatch):
    """On POSIX the per-candidate cap is RLIMIT_AS applied in a preexec_fn — the Linux equivalent of
    the Windows Job Object cap above: a candidate over the cap dies with MemoryError, one under it
    runs. 2 GB cap fits the interpreter but not an 8 GB allocation."""
    monkeypatch.setenv("EVOLVER_SANDBOX", "subprocess")
    monkeypatch.setenv("EVOLVER_MEM_LIMIT_GB", "2")
    assert sandbox._posix_rlimit_preexec() is not None

    def _run(code: str) -> int:
        p = subprocess.Popen([sys.executable, "-c", code],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             preexec_fn=sandbox._posix_rlimit_preexec())
        p.communicate(timeout=30)
        return p.returncode

    assert _run("a = bytearray(8 * 1024**3); print(len(a))") != 0   # 8 GB > 2 GB cap -> MemoryError
    assert _run("a = bytearray(64 * 1024**2); print('ok')") == 0    # 64 MB fits under the cap
