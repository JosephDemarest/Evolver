"""Paired-difference statistics for paired timings.

The harness times baseline and candidate on the SAME input each rep, so the per-rep durations are
PAIRED. Using the pairing (difference distribution + paired bootstrap) gives a tighter, correct
band than treating the two sides as independent: it detects a consistent small win that per-input
variance hides, and rejects an inconsistent 'win' that independent resampling would accept."""
from __future__ import annotations

import numpy as np

from evolver.stats import decide_speedup, summarize


def _pair(base, cand):
    return summarize(list(base)), summarize(list(cand))


def test_paired_detects_consistent_win_that_independent_misses():
    rng = np.random.default_rng(0)
    difficulty = 10.0 + 30.0 * rng.random(40)          # per-input difficulty 10..40 ms (big spread)
    base = difficulty + 0.05 * rng.standard_normal(40)
    cand = difficulty - 1.0 + 0.05 * rng.standard_normal(40)   # consistently ~1 ms faster per input
    b, c = _pair(base, cand)
    assert decide_speedup(b, c, paired=True)["significant"]       # pairing sees the consistent win
    assert not decide_speedup(b, c, paired=False)["significant"]  # independence: the spread hides it


def test_paired_rejects_inconsistent_win_that_independent_accepts():
    # Anti-correlated: the candidate is much faster on half the inputs and much slower on the
    # other half, for only a small NET mean gain. A real, consistent speedup it is NOT.
    base = [12.0, 8.0] * 20
    cand = [6.4, 10.4] * 20
    b, c = _pair(base, cand)
    assert not decide_speedup(b, c, paired=True)["significant"]   # paired: inconsistent -> tie
    assert decide_speedup(b, c, paired=False)["significant"]      # independence is fooled


def test_decide_speedup_defaults_to_paired_and_records_samples():
    b, c = _pair([10.0] * 20, [8.0] * 20)
    d = decide_speedup(b, c)
    assert d["paired"] is True
    assert d["samples"]["candidate"] == [8.0] * 20    # raw per-rep durations persisted for audit
