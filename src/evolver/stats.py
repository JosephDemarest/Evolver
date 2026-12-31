"""Speedup statistics.

The acceptance rule is deliberately conservative. A candidate is "faster" only if it clears both:
  (1) the mean improvement exceeds a TIE band derived from MEASURED noise: a
      k-sigma band on the DIFFERENCE OF MEANS, i.e. k * sqrt(sem_base^2+sem_cand^2)
      where sem = std/sqrt(n). Using the standard error of the mean (not the raw
      per-sample std) is what makes the band correct for noisy/slow baselines: a
      large per-sample variance must not mask a real speedup of the mean.
  (2) a bootstrap CI on the speedup ratio has its lower bound > 1.0.
Numpy-only (no scipy). Raw per-rep durations are retained by the caller so a
verdict can be re-derived/audited later.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class TimingStats:
    n: int
    mean_ms: float
    std_ms: float
    median_ms: float
    min_ms: float
    p05_ms: float
    p95_ms: float
    cv: float
    raw: list[float] = field(default_factory=list)

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d.pop("raw", None)
        return d


def summarize(durations_ms: list[float]) -> TimingStats:
    a = np.asarray(durations_ms, dtype=float)
    mean = float(a.mean())
    std = float(a.std(ddof=1)) if a.size > 1 else 0.0
    return TimingStats(
        n=int(a.size), mean_ms=mean, std_ms=std,
        median_ms=float(np.median(a)), min_ms=float(a.min()),
        p05_ms=float(np.percentile(a, 5)), p95_ms=float(np.percentile(a, 95)),
        cv=(std / mean if mean else 0.0), raw=[float(x) for x in a],
    )


def _bootstrap_ratio_ci(base: np.ndarray, cand: np.ndarray, *, n_boot: int = 5000,
                        alpha: float = 0.05, seed: int = 12345) -> tuple[float, float]:
    """CI on speedup = mean(base)/mean(cand) via the INDEPENDENT percentile bootstrap (resamples
    each side separately). Use only when the two samples are NOT paired (e.g. unequal n)."""
    rng = np.random.default_rng(seed)
    nb, nc = base.size, cand.size
    ratios = np.empty(n_boot)
    for i in range(n_boot):
        bm = base[rng.integers(0, nb, nb)].mean()
        cm = cand[rng.integers(0, nc, nc)].mean()
        ratios[i] = bm / cm if cm > 0 else np.inf
    lo = float(np.percentile(ratios, 100 * alpha / 2))
    hi = float(np.percentile(ratios, 100 * (1 - alpha / 2)))
    return lo, hi


def _paired_ratio_ci(base: np.ndarray, cand: np.ndarray, *, n_boot: int = 5000,
                     alpha: float = 0.05, seed: int = 12345) -> tuple[float, float]:
    """CI on speedup = mean(base)/mean(cand) via the PAIRED percentile bootstrap: resample rep
    indices ONCE and apply them to BOTH arrays, so the per-input correlation (baseline and
    candidate are timed on the same input each rep) is preserved. This is tighter and correct vs
    resampling the two sides independently — common input-difficulty variance cancels in the ratio."""
    rng = np.random.default_rng(seed)
    n = base.size  # callers guarantee base.size == cand.size for the paired path
    ratios = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        cm = cand[idx].mean()
        ratios[i] = base[idx].mean() / cm if cm > 0 else np.inf
    lo = float(np.percentile(ratios, 100 * alpha / 2))
    hi = float(np.percentile(ratios, 100 * (1 - alpha / 2)))
    return lo, hi


def decide_speedup(baseline: TimingStats, candidate: TimingStats, *,
                   tie_sigma_mult: float = 3.0, alpha: float = 0.05,
                   min_speedup: float = 1.0, paired: bool = True) -> dict:
    base = np.asarray(baseline.raw, dtype=float)
    cand = np.asarray(candidate.raw, dtype=float)
    speedup = baseline.mean_ms / candidate.mean_ms if candidate.mean_ms else float("inf")

    # The harness times baseline and candidate on the SAME input each rep, so the per-rep durations
    # are PAIRED. Use the paired difference distribution (and a paired bootstrap) — the standard
    # error of the MEAN DIFFERENCE, std(base-cand)/sqrt(n), cancels common input-difficulty
    # variance and gives a tighter, correct band than assuming independence. Fall back to the
    # independence assumption only when the two samples can't be paired (unequal n / n<2).
    use_paired = bool(paired and base.size == cand.size and base.size > 1)
    if use_paired:
        d = base - cand
        se_diff = float(d.std(ddof=1) / math.sqrt(base.size))
        ci_lo, ci_hi = _paired_ratio_ci(base, cand, alpha=alpha)
    else:
        sem_b = baseline.std_ms / math.sqrt(max(baseline.n, 1))
        sem_c = candidate.std_ms / math.sqrt(max(candidate.n, 1))
        se_diff = math.sqrt(sem_b * sem_b + sem_c * sem_c)
        if base.size > 1 and cand.size > 1:
            ci_lo, ci_hi = _bootstrap_ratio_ci(base, cand, alpha=alpha)
        else:
            ci_lo, ci_hi = speedup, speedup

    tie_band_ms = tie_sigma_mult * se_diff
    beats_band = (baseline.mean_ms - candidate.mean_ms) > tie_band_ms
    significant = bool(beats_band and ci_lo > max(min_speedup, 1.0))
    return {
        "speedup": speedup,
        "significant": significant,
        "paired": use_paired,
        "tie_band_ms": tie_band_ms,
        "ci95_speedup": [ci_lo, ci_hi],
        "baseline": baseline.as_dict(),
        "candidate": candidate.as_dict(),
        "samples": {"baseline": [float(x) for x in base],   # raw per-rep durations, for audit
                    "candidate": [float(x) for x in cand]},
        "reason": _reason(speedup, beats_band, ci_lo, significant),
        "summary": f"{speedup:.2f}x",
    }


def _reason(speedup: float, beats_band: bool, ci_lo: float, significant: bool) -> str:
    if significant:
        return f"{speedup:.2f}x faster (CI lower {ci_lo:.2f}x > 1, beats noise band)"
    if speedup <= 1.0:
        return f"not faster ({speedup:.2f}x)"
    if not beats_band:
        return f"within noise band — TIE ({speedup:.2f}x)"
    return f"speedup CI includes ~1.0 ({speedup:.2f}x, CI lower {ci_lo:.2f}x)"


def decide_improvement(baseline: TimingStats, candidate: TimingStats, *,
                       higher_better: bool = False, **kw) -> dict:
    """Direction-aware wrapper over `decide_speedup`.

    For a lower-is-better metric (latency, the default) this IS
    `decide_speedup(baseline, candidate)`: `speedup` = baseline/candidate, accepted
    when the candidate is faster. For a higher-is-better metric (throughput, tokens/
    sec) it swaps the comparison so `speedup` = candidate/baseline (the improvement
    factor), accepted when the candidate is genuinely higher — reusing the same
    SEM tie-band + bootstrap-CI machinery unchanged.
    """
    if not higher_better:
        return decide_speedup(baseline, candidate, **kw)
    d = decide_speedup(candidate, baseline, **kw)        # swap: 'higher' reads as 'better'
    d["baseline"], d["candidate"] = baseline.as_dict(), candidate.as_dict()  # true roles
    # The swap also reversed the raw `samples` lists; restore them so each label maps to its
    # real input (audit consumers index samples by 'baseline'/'candidate').
    d["samples"]["baseline"], d["samples"]["candidate"] = (
        d["samples"]["candidate"], d["samples"]["baseline"])
    return d


# At n==1, std(ddof=1) is undefined for a single sample, so the k-sigma noise band collapses to
# 0.0 (see `decide_gain` below) — there is no variance-based backstop at all, and the significance
# check degrades to a bare `mean_d > min_gain`. Scale up the floor itself to compensate: a single
# held-out unit must clear a materially higher bar than the multi-sample floor before it can, on
# its own, "prove" a gain. This is a defensive tightening (n==1 is structurally rare for the only
# consumer, crunch_model's held-out moon count), not a response to an observed false accept.
_N1_MIN_GAIN_MULTIPLIER = 3.0


def decide_gain(baseline: TimingStats, candidate: TimingStats, *,
                min_gain: float = 0.003, tie_sigma_mult: float = 3.0) -> dict:
    """Significance test for an ADDITIVE metric (e.g. per-moon Spearman correlation),
    where values can be ~0 or negative so a ratio is meaningless.

    Baseline and candidate are scored on the SAME held-out units (moons), so we test
    the PAIRED difference: accept only if the mean per-unit gain exceeds both a
    k-sigma noise band (k * std/√n of the paired differences) AND a floor `min_gain`.
    This is the corr-domain analogue of the latency tie-band — a candidate that only
    looks better by selection noise on the validation set is rejected.

    At n==1 there is no variance estimate (the noise band is always 0.0), so the floor
    is scaled by `_N1_MIN_GAIN_MULTIPLIER` to keep a single-sample "win" from sliding
    through on a bare `mean_d > min_gain` check with zero statistical backstop.
    """
    b = np.asarray(baseline.raw, dtype=float)
    c = np.asarray(candidate.raw, dtype=float)
    n = min(b.size, c.size)
    if n == 0:
        return {"gain": 0.0, "significant": False, "baseline_mean": 0.0,
                "candidate_mean": 0.0, "band": 0.0, "speedup": None, "n": 0,
                "reason": "no scored units", "summary": "+0.0000 corr"}
    d = c[:n] - b[:n]
    mean_d = float(d.mean())
    se = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    band = tie_sigma_mult * se
    # n==1 has no variance-based backstop (band is always 0.0 above) — raise the floor itself
    # to compensate. n>=2 keeps the bare min_gain unchanged.
    effective_min_gain = min_gain * _N1_MIN_GAIN_MULTIPLIER if n == 1 else min_gain
    significant = bool(mean_d > band and mean_d > effective_min_gain)
    bm, cm = float(b.mean()), float(c.mean())
    reason = (f"{mean_d:+.4f} corr (beats noise band {band:.4f}, > min {effective_min_gain})"
              if significant else
              f"no significant gain ({mean_d:+.4f}, "
              f"need > max(band {band:.4f}, {effective_min_gain}))")
    return {
        "gain": mean_d, "significant": significant,
        "baseline_mean": bm, "candidate_mean": cm, "band": band, "n": n,
        "speedup": (cm / bm if abs(bm) > 1e-9 else None),  # informational only
        "samples": {"baseline": [float(x) for x in b[:n]],  # raw per-unit scores, for audit
                    "candidate": [float(x) for x in c[:n]]},
        "reason": reason, "summary": f"{mean_d:+.4f} corr",
    }


def decide_quality(token_match: float, mean_kl: float, max_kl: float, *,
                   min_token_match: float = 0.99, max_mean_kl: float = 0.02,
                   max_max_kl: float = 0.5) -> dict:
    """Model-quality gate for LM-inference candidates.

    An optimized model must keep the reference model's behavior, or a "faster" kernel could silently
    degrade outputs. `token_match` is the exact-match rate of greedily generated tokens vs the
    reference — now computed by the TRUSTED supervisor across the quality decode AND every timed rep
    (the worst is reported), so it is unforgeable and is the BINDING gate: any changed greedy token
    rejects the candidate. `mean_kl`/`max_kl` (per-step KL(ref||cand), nats) are retained as ADVISORY
    telemetry only — they cannot be verified without running candidate code in the trusted process,
    so they no longer gate. The thresholds are still reported for visibility.
    """
    ok = bool(token_match >= min_token_match)
    reason = (f"quality preserved (token_match={token_match:.4f}>={min_token_match}; "
              f"advisory mean_kl={mean_kl:.4g}, max_kl={max_kl:.4g})"
              if ok else
              f"quality degraded (token_match={token_match:.4f} vs >={min_token_match}; "
              f"advisory mean_kl={mean_kl:.4g}, max_kl={max_kl:.4g})")
    return {
        "quality_ok": ok,
        "token_match": float(token_match),
        "mean_kl": float(mean_kl),
        "max_kl": float(max_kl),
        "thresholds": {"min_token_match": min_token_match,
                       "max_mean_kl": max_mean_kl, "max_max_kl": max_max_kl},
        "reason": reason,
    }
