"""Host resource detection + auto-sizing — stdlib only, cross-platform.

Sizes a run to a FRACTION of the host (default 0.9 — never 100%): worker count, BLAS threads per
worker, and the three memory env vars the sandbox governor/caps read (`EVOLVER_MEM_LIMIT_GB`,
`EVOLVER_TOTAL_MEM_LIMIT_GB`, `EVOLVER_MIN_FREE_GB`). Container-aware on Linux (cgroup cpu affinity +
memory limit) so a 2-vCPU pod sizes to 2, not to the 128-core host it shares.

`available_gb()` is also the cross-platform free-RAM source the sandbox governor delegates to, so the
host-freeze guard works on Linux — not just Windows.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

_GB = 1 << 30
DEFAULT_FRACTION = 0.9
DEFAULT_PER_CAND_GB = 4.0
_MAX_WORKERS = 64           # hard ceiling regardless of what we detect


@dataclass(frozen=True)
class HostResources:
    cpu: int                # usable logical CPUs (affinity/cgroup-aware)
    total_gb: float         # total physical RAM (capped by a cgroup limit if present); 0 if unknown
    available_gb: float     # free RAM right now; inf if undetectable


@dataclass(frozen=True)
class AutoSizing:
    workers: int
    blas_threads: int
    mem_limit_gb: float         # per-candidate cap (EVOLVER_MEM_LIMIT_GB)
    total_mem_limit_gb: float   # aggregate cap across candidates (EVOLVER_TOTAL_MEM_LIMIT_GB); 0 if unknown
    min_free_gb: float          # keep at least this much RAM free (EVOLVER_MIN_FREE_GB)


# --- raw detection ----------------------------------------------------------------------------

def cpu_count() -> int:
    """Usable logical CPUs — honors cpuset/cgroup affinity on Linux (so a pinned pod isn't sized to
    the whole host); falls back to os.cpu_count()."""
    try:
        return max(1, len(os.sched_getaffinity(0)))   # Linux only
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def _meminfo_kb(key: str) -> float | None:
    try:
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                if line.startswith(key):
                    return float(line.split()[1])      # value is in kB
    except OSError:
        return None
    return None


def _cgroup_bytes(*names: str) -> float | None:
    """First readable cgroup memory file (v2 under /sys/fs/cgroup, v1 under .../memory). Returns
    bytes, or None when absent / unlimited / unreadable."""
    for base in ("/sys/fs/cgroup", "/sys/fs/cgroup/memory"):
        for name in names:
            try:
                with open(os.path.join(base, name), encoding="ascii") as fh:
                    raw = fh.read().strip()
            except OSError:
                continue
            if raw in ("", "max"):
                return None
            try:
                v = float(raw)
            except ValueError:
                return None
            if v <= 0 or v >= (1 << 62):               # v1 "unlimited" sentinel is enormous
                return None
            return v
    return None


def _win_mem() -> tuple[float, float] | None:
    """(total_gb, available_gb) on Windows via GlobalMemoryStatusEx; None elsewhere/on error."""
    if os.name != "nt":
        return None
    try:
        import ctypes

        class _MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32),
                        ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                        ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64),
                        ("ullTotalVirtual", ctypes.c_uint64), ("ullAvailVirtual", ctypes.c_uint64),
                        ("ullAvailExtendedVirtual", ctypes.c_uint64)]
        m = _MS()
        m.dwLength = ctypes.sizeof(m)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return None
        return m.ullTotalPhys / _GB, m.ullAvailPhys / _GB
    except Exception:
        return None


def total_gb() -> float:
    """Total usable RAM in GB (host RAM, capped by a cgroup memory limit if one applies). 0 if unknown."""
    win = _win_mem()
    if win is not None:
        return win[0]
    mt = _meminfo_kb("MemTotal:")
    total = (mt * 1024 / _GB) if mt else 0.0
    cg = _cgroup_bytes("memory.max", "memory.limit_in_bytes")
    if cg is not None:
        cg_gb = cg / _GB
        total = min(total, cg_gb) if total else cg_gb
    return total


def available_gb() -> float:
    """Free RAM in GB. inf when undetectable (fail-open: the governor won't block if it can't measure
    — the per-process + aggregate caps remain the hard backstop). On Linux, accounts for the cgroup's
    own headroom so it's accurate inside a container."""
    win = _win_mem()
    if win is not None:
        return win[1]
    ma = _meminfo_kb("MemAvailable:")
    if ma is None:
        return float("inf")
    avail = ma * 1024 / _GB
    lim = _cgroup_bytes("memory.max", "memory.limit_in_bytes")
    cur = _cgroup_bytes("memory.current", "memory.usage_in_bytes")
    if lim is not None and cur is not None:
        avail = min(avail, max(0.0, (lim - cur) / _GB))
    return max(0.0, avail)


def detect() -> HostResources:
    return HostResources(cpu=cpu_count(), total_gb=round(total_gb(), 2),
                         available_gb=round(available_gb(), 2))


# --- auto-sizing ------------------------------------------------------------------------------

def _env_float(name: str, default: float) -> float:
    try:
        v = float(os.environ.get(name, "") or default)
        return v if v > 0 else default
    except ValueError:
        return default


def autosize(res: HostResources | None = None, *, fraction: float | None = None,
             compute_cap: int = 0, timed: bool = False) -> AutoSizing:
    """Size a run to `fraction` of the host — never 100%.

    workers is the min of a CPU budget (floor(cores*f)) and a RAM budget (how many per-candidate
    caps fit in the RAM left after keeping `min_free` free), clamped to `compute_cap` and a hard
    ceiling. BLAS threads are chosen so workers*blas never oversubscribes the cores, except for a
    `timed` task, which stays on one: sub-millisecond kernels on a multi-threaded BLAS are noisy
    enough to flip an accept/reject verdict.
    """
    res = res or detect()
    f = fraction if fraction is not None else _env_float("EVOLVER_AUTOSIZE_FRACTION", DEFAULT_FRACTION)
    f = min(max(f, 0.1), 0.95)
    per_cand_default = _env_float("EVOLVER_AUTOSIZE_PER_CAND_GB", DEFAULT_PER_CAND_GB)
    max_workers = max(1, int(_env_float("EVOLVER_MAX_WORKERS", float(_MAX_WORKERS))))
    # RAM permanently off-limits to candidates — for a co-resident process autosize() can't see or
    # control (a local Ollama server lazy-loading a model is the motivating case: it isn't a
    # candidate subprocess, so it's outside the Windows Job Object cap, and it can grow well AFTER
    # this single free-RAM snapshot was taken). Comes off the top before any budget math so the
    # published min-free floor — which the live per-spawn re-check compares real OS free RAM
    # against — actually protects that headroom instead of being silently squeezed out.
    reserve = max(0.0, _env_float("EVOLVER_RESERVE_GB", 0.0))

    cores = max(1, res.cpu)
    ram_known = res.total_gb > 0
    total = max(0.0, res.total_gb - reserve) if ram_known else 0.0
    cpu_workers = max(1, math.floor(cores * f))

    if ram_known and total >= 1.0:
        # Below 1.0 GB of (post-reserve) total, the tiny-box relax below and the usable-RAM floor
        # would each independently clamp to their own 0.5 GB minimum and double-count the same
        # sliver of nonexistent RAM (min_free + usable summing past the real box) — so that regime
        # is handled by the branch below instead, which publishes one consistent "no aggregate
        # room" answer rather than two floors that don't add up.
        min_free = max(2.0, total * (1.0 - f))
        if total - min_free < 1.0:                     # tiny box: can't keep the ideal floor AND run one
            min_free = max(0.5, total - 1.0)           # → relax the floor so a candidate still fits
        usable = max(0.5, total - min_free)            # RAM for candidates while keeping min_free free
        per_cand = max(0.5, min(per_cand_default, usable))
        ram_workers = max(1, math.floor(usable / per_cand))
        workers = min(cpu_workers, ram_workers)
        total_mem = round(usable, 1)
        min_free += reserve   # the published floor must cover the reserve too — the live per-spawn
                               # re-check compares it against REAL OS free RAM, not RAM-after-reserve
    elif ram_known:                     # RAM known but the reserve leaves under 1GB (incl. none at all)
        # No aggregate cap can be published (total_mem stays 0 -> EVOLVER_TOTAL_MEM_LIMIT_GB is
        # omitted by as_env()), so the per-candidate cap is the ONLY Job-Object backstop left. It
        # must shrink to the same "essentially nothing" floor as the tiny-box relaxation above —
        # NOT the unconstrained per_cand_default — otherwise a runaway candidate could commit RAM
        # the operator explicitly declared doesn't exist, which is the exact host-freeze this env
        # var exists to prevent.
        #
        # min_free is clamped to res.total_gb (the physical ceiling): a misconfigured reserve
        # (operator typo — extra zero, MB/GB mixup) that exceeds total RAM must not publish a
        # physically-unachievable floor. sandbox.py's _acquire_mem_slot() blocks a candidate spawn
        # until LIVE free RAM clears this floor; an unachievable floor (> total_gb, since real free
        # RAM can never exceed total RAM) can NEVER pass that check, so every single spawn would
        # burn the full _MEM_WAIT_MAX_S (180s) before falling through to forced admission — the
        # exact "parked worker" host-freeze failure mode this whole diff exists to prevent, just
        # reintroduced via the RAM admission gate instead of the HTTP retry path it was fixed for.
        # Capping at total_gb keeps the floor at least theoretically satisfiable (an idle box at
        # ~100% free RAM) while still being the tightest floor the situation allows.
        min_free, per_cand, total_mem = min(max(0.5, reserve), res.total_gb), 0.5, 0.0
        workers = 1
    else:                                                # RAM genuinely undetectable — size by CPU only,
        min_free, per_cand, total_mem = 2.0 + reserve, per_cand_default, 0.0   # as before (+ the reserve)
        workers = cpu_workers

    workers = min(workers, max_workers)
    if compute_cap > 0:
        workers = min(workers, compute_cap)

    blas = 1 if timed else max(1, cores // workers)
    while workers * blas > cores and blas > 1:
        blas -= 1

    return AutoSizing(workers=workers, blas_threads=blas, mem_limit_gb=round(per_cand, 1),
                      total_mem_limit_gb=total_mem, min_free_gb=round(min_free, 1))


def as_env(sz: AutoSizing) -> dict[str, str]:
    """The EVOLVER_* env vars that encode an AutoSizing (consumed by the launcher + sandbox)."""
    env = {"EVOLVER_WORKERS": str(sz.workers),
           "EVOLVER_BLAS_THREADS": str(sz.blas_threads),
           "EVOLVER_MEM_LIMIT_GB": f"{sz.mem_limit_gb:g}",
           "EVOLVER_MIN_FREE_GB": f"{sz.min_free_gb:g}"}
    if sz.total_mem_limit_gb > 0:
        env["EVOLVER_TOTAL_MEM_LIMIT_GB"] = f"{sz.total_mem_limit_gb:g}"
    return env


def apply_to_env(sz: AutoSizing, *, override: bool = False) -> dict[str, str]:
    """Write the autosized EVOLVER_* vars into os.environ. By default uses setdefault, so any value
    the user set explicitly (shell / .env) always WINS. Returns the keys actually applied."""
    applied: dict[str, str] = {}
    for key, val in as_env(sz).items():
        if override or key not in os.environ:
            os.environ[key] = val
            applied[key] = val
    return applied
