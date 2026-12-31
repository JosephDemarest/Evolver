"""Auto-sizing must scale to a fraction of the host (never 100%), never oversubscribe cores, keep a
RAM floor, and fit at least one candidate even on a tiny box. Pure-logic + monkeypatched detection,
so it runs on every platform."""
from __future__ import annotations

import os

from evolver import resources as R
from evolver.resources import HostResources, autosize
from evolver.tasks import get_task


def _sz(cpu, total, **kw):
    return autosize(HostResources(cpu=cpu, total_gb=float(total), available_gb=float(total) * 0.9), **kw)


def test_invariants_across_a_grid():
    for cpu in (1, 2, 4, 8, 16, 32, 64, 128):
        for total in (2, 4, 8, 16, 32, 64, 128, 256):
            sz = _sz(cpu, total, fraction=0.75)
            assert 1 <= sz.workers <= cpu                       # never 0, never more than cores
            assert sz.workers * sz.blas_threads <= cpu          # never oversubscribe the CPU
            assert sz.mem_limit_gb >= 0.5
            assert sz.min_free_gb >= (2.0 if total >= 4 else 0.5)   # floor relaxes only on a tiny box
            # candidates + the free floor never claim more than the box has
            assert sz.total_mem_limit_gb + sz.min_free_gb <= total + 0.05
            assert sz.mem_limit_gb <= sz.total_mem_limit_gb + 0.05   # at least one candidate fits


def test_big_box_7950x3d():
    sz = _sz(32, 64, fraction=0.75)         # min_free 16, usable 48, per_cand 4 -> 12 workers
    assert sz.workers == 12
    assert sz.blas_threads == 2             # 12*2 = 24 <= 32
    assert sz.min_free_gb == 16.0
    assert sz.total_mem_limit_gb == 48.0


def test_midrange_box():
    sz = _sz(16, 32, fraction=0.75)         # min_free 8, usable 24, per_cand 4 -> 6 workers
    assert sz.workers == 6
    assert sz.blas_threads == 2


def test_tiny_2vcpu_box_still_runs_one():
    sz = _sz(2, 4, fraction=0.75)           # the "one agent each" cloud box
    assert sz.workers == 1
    assert sz.min_free_gb == 2.0
    assert sz.mem_limit_gb <= 2.0           # shrinks per-candidate so it fits beside the free floor


def test_compute_cap_clamps_workers():
    assert _sz(32, 64, compute_cap=4).workers == 4


def test_unknown_ram_sizes_by_cpu_only():
    sz = autosize(HostResources(cpu=8, total_gb=0.0, available_gb=float("inf")), fraction=0.5)
    assert sz.workers == 4                  # floor(8 * 0.5)
    assert sz.total_mem_limit_gb == 0.0     # no aggregate cap when RAM is unknown


def test_apply_to_env_never_clobbers_explicit(monkeypatch):
    sz = _sz(16, 32)
    monkeypatch.setenv("EVOLVER_MEM_LIMIT_GB", "9")          # user pinned this
    monkeypatch.delenv("EVOLVER_BLAS_THREADS", raising=False)
    applied = R.apply_to_env(sz)
    assert os.environ["EVOLVER_MEM_LIMIT_GB"] == "9"         # explicit value preserved
    assert "EVOLVER_MEM_LIMIT_GB" not in applied
    assert os.environ["EVOLVER_BLAS_THREADS"] == str(sz.blas_threads)   # unset one gets filled


def test_reserve_gb_carves_out_room_for_a_co_resident_process(monkeypatch):
    """EVOLVER_RESERVE_GB must come off the top before ANY budget math — both the worker/per-cand
    sizing AND the published min-free floor — so a same-host process the governor doesn't control
    (e.g. a local Ollama server that lazy-loads a model after the swarm is already sized) can never
    be squeezed out. Regression for the PC-freeze: Ollama isn't a candidate subprocess, so it isn't
    bound by the Windows Job Object cap, and autosize() previously sized off a single free-RAM
    snapshot taken before Ollama had loaded anything."""
    baseline = _sz(16, 32, fraction=0.75)                     # min_free 8, usable 24, per_cand 4 -> 6 workers
    monkeypatch.setenv("EVOLVER_RESERVE_GB", "10")
    reserved = _sz(16, 32, fraction=0.75)

    assert reserved.min_free_gb >= 10.0                            # floor always covers the full reserve
    assert reserved.total_mem_limit_gb < baseline.total_mem_limit_gb  # candidates get materially less
    assert reserved.workers < baseline.workers                       # fewer workers fit in the shrunk budget
    # the reserve is NEVER claimable by candidates: cap + floor still can't exceed the physical box
    assert reserved.total_mem_limit_gb + reserved.min_free_gb <= 32 + 0.05


def test_reserve_gb_larger_than_total_still_fits_one_candidate(monkeypatch):
    monkeypatch.setenv("EVOLVER_RESERVE_GB", "100")               # absurdly large reserve vs a 32GB box
    sz = _sz(16, 32, fraction=0.75)
    assert sz.workers == 1
    assert sz.mem_limit_gb >= 0.5                                  # never degenerates to 0/negative
    # A per-candidate cap must never exceed what the (published) aggregate cap allows: with no
    # aggregate cap published (total_mem_limit_gb == 0, box has zero spare RAM), the per-candidate
    # allowance must be reined in to the same "essentially nothing" floor, not silently reset to
    # the unconstrained per_cand_default (4GB) — that would let a runaway candidate commit RAM the
    # operator explicitly declared doesn't exist, which is the exact host-freeze this env var exists
    # to prevent.
    assert sz.mem_limit_gb <= 0.5
    # min_free_gb must never exceed the box's actual physical RAM (32GB here): sandbox.py's
    # _acquire_mem_slot() compares this published floor against LIVE free RAM before every
    # candidate spawn, and can never be satisfied through the fast path if the floor is physically
    # unachievable (real free RAM tops out at total_gb, never above it) -- every spawn would then
    # burn the full _MEM_WAIT_MAX_S (180s) before falling through to forced admission, reproducing
    # the exact "parked worker" host-freeze failure mode this whole diff exists to prevent, just via
    # the RAM admission gate instead of the HTTP retry path.
    assert sz.min_free_gb <= 32.0


def test_reserve_gb_far_above_total_never_publishes_an_unsatisfiable_floor(monkeypatch):
    """A plausible operator error (extra zero, MB/GB mixup) setting EVOLVER_RESERVE_GB far above
    total RAM must not make min_free_gb grow without bound -- capped at total_gb, the published
    floor is at least THEORETICALLY satisfiable (an idle box reporting ~100% free RAM), instead of
    guaranteeing sandbox.py::_acquire_mem_slot() always times out its 180s wait on every spawn."""
    for reserve, total in ((40, 32), (100, 32), (1000, 32), (500, 16)):
        monkeypatch.setenv("EVOLVER_RESERVE_GB", str(reserve))
        sz = _sz(16, total, fraction=0.75)
        assert sz.min_free_gb <= total, (
            f"reserve={reserve} total={total}: min_free_gb={sz.min_free_gb} exceeds physical RAM")


def test_reserve_gb_equal_to_total_consumes_the_whole_box(monkeypatch):
    """reserve == total (0 GB left over) is the sharpest edge: one cent under this, the tiny-box
    relaxation in the ram_known branch already produces a small, consistent mem_limit_gb/
    total_mem_limit_gb pair. Crossing to exactly/over MUST NOT *increase* the per-candidate
    allowance just because total_mem_limit_gb resets to 0 (unpublished) -- that direction is
    backwards: less room should never mean a bigger unconstrained cap."""
    monkeypatch.setenv("EVOLVER_RESERVE_GB", "31.99")
    just_under = _sz(16, 32, fraction=0.75)
    monkeypatch.setenv("EVOLVER_RESERVE_GB", "32")
    at_total = _sz(16, 32, fraction=0.75)

    assert at_total.total_mem_limit_gb == 0.0                     # no aggregate room to publish
    assert at_total.mem_limit_gb <= just_under.mem_limit_gb + 0.05  # never jumps UP at the boundary
    assert at_total.min_free_gb >= 32.0                            # floor still covers the full reserve


def test_reserve_gb_leaving_under_1gb_never_overflows_the_box(monkeypatch):
    """A reserve that leaves LESS THAN 1GB of real headroom (but > 0, so it doesn't take the
    "reserve consumes everything" branch) must not let two independent tiny-box floors --
    usable's max(0.5, ...) and min_free's post-relax max(0.5, ...) -- each pretend the same
    sliver of nonexistent RAM is theirs. Regression: on a 32GB box, EVOLVER_RESERVE_GB=31.99
    (leftover 0.01GB) previously published total_mem_limit_gb=0.5 + min_free_gb=32.5 == 33.0,
    a full 1GB more than the box's actual 32GB."""
    for leftover in (0.9, 0.5, 0.1, 0.01, 0.001):
        monkeypatch.setenv("EVOLVER_RESERVE_GB", str(32.0 - leftover))
        sz = _sz(16, 32, fraction=0.75)
        assert sz.total_mem_limit_gb + sz.min_free_gb <= 32.0 + 0.05, (
            f"leftover={leftover}: {sz} sums past the physical 32GB box")
        assert sz.workers == 1
        assert sz.mem_limit_gb >= 0.5


def test_reserve_gb_unset_matches_prior_behavior():
    sz = _sz(16, 32, fraction=0.75)
    assert sz.min_free_gb == 8.0                    # unchanged from test_midrange_box's math
    assert sz.total_mem_limit_gb == 24.0


def test_detect_parses_meminfo(monkeypatch):
    monkeypatch.setattr(R, "_win_mem", lambda: None)         # force the POSIX path
    monkeypatch.setattr(R, "cpu_count", lambda: 8)
    monkeypatch.setattr(R, "_meminfo_kb",
                        lambda k: 16 * 1024 * 1024 if k.startswith("MemTotal") else 8 * 1024 * 1024)
    monkeypatch.setattr(R, "_cgroup_bytes", lambda *n: None)
    res = R.detect()
    assert res.cpu == 8
    assert abs(res.total_gb - 16) < 0.1
    assert abs(res.available_gb - 8) < 0.1


def test_timed_tasks_stay_on_one_blas_thread():
    """Auto-sizing must not undo the sandbox's thread pin: a sub-ms kernel on a multi-threaded BLAS is
    noisy enough to flip a verdict."""
    host = HostResources(cpu=16, total_gb=64.0, available_gb=60.0)
    assert autosize(host, compute_cap=2).blas_threads == 8
    assert autosize(host, compute_cap=2, timed=True).blas_threads == 1
    assert get_task("kernel_gelu").is_timed and get_task("lm_tiny_local").is_timed
    assert not get_task("crunch_synth").is_timed
