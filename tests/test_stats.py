"""The significance gate is load-bearing — verify it rejects noise and accepts real wins."""
import numpy as np

from evolver.stats import (decide_gain, decide_improvement, decide_quality,
                           decide_speedup, summarize)


def _stats(mean, jitter, n=200, seed=0):
    rng = np.random.default_rng(seed)
    return summarize(list(mean + jitter * rng.standard_normal(n)))


def test_noise_is_a_tie():
    base = _stats(10.0, 0.5, seed=1)
    cand = _stats(10.0, 0.5, seed=2)        # same mean, only noise differs
    d = decide_speedup(base, cand)
    assert not d["significant"], d["reason"]


def test_clear_speedup_accepted():
    base = _stats(10.0, 0.2, seed=1)
    cand = _stats(2.0, 0.1, seed=2)          # genuine 5x
    d = decide_speedup(base, cand)
    assert d["significant"]
    assert 4.0 < d["speedup"] < 6.0
    assert d["ci95_speedup"][0] > 1.0


def test_slower_rejected():
    base = _stats(2.0, 0.1, seed=1)
    cand = _stats(5.0, 0.1, seed=2)
    d = decide_speedup(base, cand)
    assert not d["significant"]
    assert d["speedup"] < 1.0


def test_noisy_baseline_real_speedup_not_a_tie():
    # Regression: a slow, HIGH-per-sample-variance baseline vs a fast candidate.
    # A raw-3*std band wrongly calls this a TIE; the SEM-based band must accept it.
    base = _stats(3.0, 1.2, n=30, seed=1)     # mean 3 ms, large jitter
    cand = _stats(0.07, 0.02, n=30, seed=2)   # genuine ~40x
    d = decide_speedup(base, cand)
    assert d["significant"], d["reason"]
    assert d["speedup"] > 10


# ---- quality gate (LM inference) ----

def test_decide_quality_accepts_faithful():
    assert decide_quality(token_match=1.0, mean_kl=0.0, max_kl=0.0)["quality_ok"]


def test_decide_quality_binds_on_token_match_kl_advisory():
    # token-match is the BINDING gate (parent-verified across the quality decode + every timed rep).
    assert not decide_quality(0.5, 0.0, 0.0)["quality_ok"]     # token-match below threshold -> reject
    assert decide_quality(1.0, 0.0, 0.0)["quality_ok"]         # full token-match -> accept
    # KL is ADVISORY now (can't be verified without running candidate code in the trusted process):
    # a high KL with full token-match no longer rejects, but is still reported for visibility.
    hi_kl = decide_quality(1.0, 0.5, 5.0)
    assert hi_kl["quality_ok"] is True
    assert hi_kl["mean_kl"] == 0.5 and hi_kl["max_kl"] == 5.0


def test_decide_improvement_latency_matches_decide_speedup():
    base = _stats(10.0, 0.2, seed=1)
    cand = _stats(2.0, 0.1, seed=2)
    a = decide_improvement(base, cand, higher_better=False)
    b = decide_speedup(base, cand)
    assert a["significant"] == b["significant"]
    assert abs(a["speedup"] - b["speedup"]) < 1e-9


def test_decide_improvement_throughput_direction():
    base = _stats(50.0, 1.0, seed=1)          # 50 tok/s baseline
    cand = _stats(100.0, 1.0, seed=2)         # 100 tok/s candidate (higher is better)
    d = decide_improvement(base, cand, higher_better=True)
    assert d["significant"]
    assert 1.8 < d["speedup"] < 2.2           # ~2x throughput improvement
    slow = _stats(40.0, 1.0, seed=3)          # lower throughput → rejected
    assert not decide_improvement(base, slow, higher_better=True)["significant"]


def test_decide_improvement_throughput_samples_match_labels():
    # For higher_better the impl swaps args into decide_speedup, then restores the labelled
    # summaries — but the raw `samples` lists must be restored to match their labels too.
    base = summarize([50.0, 51.0, 49.0, 50.5, 49.5])   # baseline throughput
    cand = summarize([100.0, 101.0, 99.0, 100.5, 99.5])  # candidate throughput (higher = better)
    d = decide_improvement(base, cand, higher_better=True)
    # samples["baseline"] must be the BASELINE input, not the candidate's.
    assert d["samples"]["baseline"] == base.raw, d["samples"]
    assert d["samples"]["candidate"] == cand.raw, d["samples"]
    # and they must be consistent with the restored summary means.
    assert d["baseline"]["mean_ms"] == base.mean_ms
    assert d["candidate"]["mean_ms"] == cand.mean_ms


# ---- decide_gain n=1 noise-band collapse ----
# At n=1, std(ddof=1) is undefined for a single sample, so `se`/`band` collapse to 0.0 — the
# significance check degrades to a bare `mean_d > min_gain` with ZERO variance-based backstop.
# A single lucky held-out unit could then "prove" a gain with no statistical support at all.

def test_decide_gain_n1_bare_min_gain_no_longer_significant():
    # A single paired sample whose gain clears the BARE min_gain by a hair (+0.0001) must NOT be
    # accepted at n=1: there is no variance backstop, so the floor itself must do more work.
    base = summarize([0.0])
    cand = summarize([0.0031])                 # min_gain (0.003) + 0.0001
    d = decide_gain(base, cand, min_gain=0.003)
    assert d["n"] == 1
    assert not d["significant"], d["reason"]


def test_decide_gain_n3_same_gain_still_significant_with_tight_variance():
    # Sanity check: the SAME absolute gain (+0.0031) at n=3, with variance tight enough to beat the
    # k-sigma noise band, must STILL be accepted. This proves the fix only special-cases n==1 —
    # it is not a blanket min_gain increase that would also break existing n>=2 behavior.
    base = summarize([0.0, 0.0, 0.0])
    cand = summarize([0.0030, 0.0031, 0.0032])  # mean +0.0031, tiny spread -> tiny noise band
    d = decide_gain(base, cand, min_gain=0.003)
    assert d["n"] == 3
    assert d["significant"], d["reason"]


def test_decide_gain_surfaces_n_in_result():
    base = summarize([0.0, 0.0, 0.0, 0.0, 0.0])
    cand = summarize([0.01, 0.02, 0.03, 0.04, 0.05])
    d = decide_gain(base, cand, min_gain=0.003)
    assert d["n"] == 5
