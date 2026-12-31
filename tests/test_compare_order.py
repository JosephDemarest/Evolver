"""The paired-timing compare path alternates which side runs first each rep (so systematic drift —
cache warmup, thermal — can't bias one side), while keeping bd[r]/cd[r] paired on the same input."""
from __future__ import annotations

import time

from evolver.tasks._harness import _paired_time


def test_paired_time_alternates_order_and_stays_paired():
    order = []
    bd, cd, cand_outs, (b_bench, c_bench) = _paired_time(
        cb=lambda x: order.append(("b", x)),
        cc=lambda x: ((order.append(("c", x))), f"out{x}")[1],   # candidate returns a per-rep value
        gen=lambda s: s, warmup=0, reps=4, seed0=100,
        use_cuda=False, torch_mode=False, perf=time.perf_counter, wall=time.monotonic)
    sides = [s for s, _ in order]
    assert sides == ["b", "c", "c", "b", "b", "c", "c", "b"]   # first-mover alternates each rep
    assert [x for s, x in order if s == "b"] == [100, 101, 102, 103]
    assert [x for s, x in order if s == "c"] == [100, 101, 102, 103]   # both see the SAME input/rep
    assert len(bd) == 4 and len(cd) == 4
    # the candidate's per-rep output is captured (in rep order), so the supervisor can validate it
    assert cand_outs == ["out100", "out101", "out102", "out103"]
    # the per-side bench-loop wall brackets are reported (supervisor floors EACH side's summed
    # durations against its OWN bracket, catching a one-sided under-reporting forgery)
    assert isinstance(b_bench, float) and b_bench >= 0.0
    assert isinstance(c_bench, float) and c_bench >= 0.0
