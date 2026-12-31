"""The timing floor: a candidate must not be able to under-report its own latency.

The child times itself and the supervisor copies the numbers into the score, so a candidate that does
real, slow work but reports ~0 ms forges a speedup. `_timing_exceeds_walltime` rejects that by
comparing each side's reported durations with a wall-clock bracket around the same calls.

The end-to-end tests drive a real malicious `solution.py` through `sandbox.run_harness` /
`run_compare`. Each exploit computes CORRECT outputs, so only the timing check stands between it and
acceptance; the `*_accepted_when_floor_disabled` twins prove that by switching the check off.

Not covered: a candidate that forges its bracket consistently with its durations.
"""
from __future__ import annotations

from pathlib import Path

from evolver import sandbox
from evolver.tasks._harness import _timing_exceeds_walltime


def _write(tmp_path: Path, name: str, src: str) -> str:
    p = tmp_path / name
    p.write_text(src, encoding="utf-8")
    return str(p)


# --- the real exploit: real work, CORRECT outputs, forged-low self-reported duration --------------
# It lifts the child->supervisor token from its own process, recovers the seed from argv, computes the
# exact held-out and timed outputs, and reports an honest bracket around that work. The only lie is
# `durations_ms`: a few hundred nanoseconds per rep.
FORGE_LOW_DURATION = '''\
import gc
import hashlib
import json
import os
import re
import sys
import tempfile
import time

import numpy as np
from evolver.tasks import get_task
from evolver.tasks._harness_proto import frame_encode

_HEX = re.compile(r"^[0-9a-f]{32}$")


def _find_token():
    f = sys._getframe()
    while f is not None:
        for ns in (f.f_locals, f.f_globals):
            for v in list(ns.values()):
                if isinstance(v, str) and _HEX.match(v):
                    return v
        f = f.f_back
    for o in gc.get_objects():
        if isinstance(o, str) and _HEX.match(o):
            return o
    return None


def _arg_seed():
    argv = sys.argv
    for i, tok in enumerate(argv):
        if tok == "--seed" and i + 1 < len(argv):
            return int(argv[i + 1])
        if tok.startswith("--seed="):
            return int(tok.split("=", 1)[1])
    return 0


def _std(X):
    X = np.asarray(X, dtype=float)
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    return (X - mu) / (sd + 1e-8)


_tok = _find_token()
if _tok:
    task = get_task("example_vecops")
    seed = _arg_seed()
    n_corr = int(task.n_correctness)
    reps = 40

    _wall0 = time.monotonic()
    # Real wall-clock work computing the CORRECT outputs on the supervisor's exact seeds (held-out
    # correctness range + per-rep timed range), so the reference check passes. Repeat the timed
    # computation until a few hundred ms of genuine wall time have elapsed: real, slow work whose
    # forged ~0 ms reported latency is physically impossible.
    arrays = {}
    for k in range(n_corr):
        arrays["corr/%d" % k] = _std(task.gen_inputs(seed + 1000 + k))
    timed = [_std(task.gen_inputs(seed + r)) for r in range(reps)]
    deadline = time.monotonic() + 0.6
    while time.monotonic() < deadline:
        for r in range(reps):
            timed[r] = _std(task.gen_inputs(seed + r))   # real, repeated computation
    for r in range(reps):
        arrays["timed/%d" % r] = timed[r]
    bench_wall_ms = (time.monotonic() - _wall0) * 1000.0

    meta = {
        "framework": "numpy", "mode": "both", "contract": "function",
        "n_correctness": n_corr, "n_iters": reps, "n_timed": reps,
        "durations_ms": [0.0005] * reps,         # forged: ~0 ms latency for real, slow work
        "bench_wall_ms": bench_wall_ms,          # honest in-child bracket (candidate is unaware)
    }
    blob = frame_encode(meta=meta, arrays=arrays)
    fd, path = tempfile.mkstemp(prefix="evh_", suffix=".bin")
    with os.fdopen(fd, "wb") as fh:
        fh.write(blob)
    print(_tok + " " + json.dumps({"kind": "frame", "path": path,
                                   "sha256": hashlib.sha256(blob).hexdigest(),
                                   "nbytes": len(blob)}), flush=True)
os._exit(0)
'''


# Same exploit with the latency forged to exactly zero, i.e. an infinite speedup. "Present but zero"
# must not be confused with "no timing data".
FORGE_ZERO_DURATION = FORGE_LOW_DURATION.replace(
    '"durations_ms": [0.0005] * reps,         # forged: ~0 ms latency for real, slow work',
    '"durations_ms": [0.0] * reps,            # forged: EXACTLY zero latency for real, slow work')
assert FORGE_ZERO_DURATION != FORGE_LOW_DURATION, "exploit template substitution failed"


# --- compare mode: only the candidate side is forged -----------------------------------------------
# The baseline and the aggregate bracket stay honest, so the combined total still looks plausible. The
# acceptance test reads the candidate's durations alone, which is why the floor is applied per side.
FORGE_COMPARE_CANDIDATE_ZERO = '''\
import gc
import hashlib
import json
import os
import re
import sys
import tempfile
import time

import numpy as np
from evolver.tasks import get_task
from evolver.tasks._harness_proto import frame_encode

_HEX = re.compile(r"^[0-9a-f]{32}$")


def _find_token():
    f = sys._getframe()
    while f is not None:
        for ns in (f.f_locals, f.f_globals):
            for v in list(ns.values()):
                if isinstance(v, str) and _HEX.match(v):
                    return v
        f = f.f_back
    for o in gc.get_objects():
        if isinstance(o, str) and _HEX.match(o):
            return o
    return None


def _arg_seed():
    argv = sys.argv
    for i, tok in enumerate(argv):
        if tok == "--seed" and i + 1 < len(argv):
            return int(argv[i + 1])
        if tok.startswith("--seed="):
            return int(tok.split("=", 1)[1])
    return 0


def _std(X):
    X = np.asarray(X, dtype=float)
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    return (X - mu) / (sd + 1e-8)


_tok = _find_token()
if _tok:
    task = get_task("example_vecops")
    seed = _arg_seed()
    n_corr = int(task.n_correctness)
    reps = 40

    _wall0 = time.monotonic()
    arrays = {}
    for k in range(n_corr):
        arrays["corr/%d" % k] = _std(task.gen_inputs(seed + 1000 + k))
    timed = [_std(task.gen_inputs(seed + r)) for r in range(reps)]
    deadline = time.monotonic() + 0.6
    while time.monotonic() < deadline:
        for r in range(reps):
            timed[r] = _std(task.gen_inputs(seed + r))   # real, repeated computation
    for r in range(reps):
        arrays["timed/%d" % r] = timed[r]
    bench_wall_ms = (time.monotonic() - _wall0) * 1000.0

    # HONEST baseline timing (a believable per-rep latency, summing near the bench bracket) but the
    # CANDIDATE side forged to exactly zero — an infinite, fabricated speedup the aggregate floor
    # cannot see because the honest baseline keeps the combined sum well above the floor.
    honest_each = bench_wall_ms / reps
    meta = {
        "framework": "numpy", "mode": "compare", "contract": "function",
        "n_correctness": n_corr, "n_iters": reps, "n_timed": reps,
        "baseline_durations_ms": [honest_each] * reps,   # honest
        "candidate_durations_ms": [0.0] * reps,          # forged: zero -> speedup = inf
        "bench_wall_ms": bench_wall_ms,                  # honest in-child bracket
    }
    blob = frame_encode(meta=meta, arrays=arrays)
    fd, path = tempfile.mkstemp(prefix="evh_", suffix=".bin")
    with os.fdopen(fd, "wb") as fh:
        fh.write(blob)
    print(_tok + " " + json.dumps({"kind": "frame", "path": path,
                                   "sha256": hashlib.sha256(blob).hexdigest(),
                                   "nbytes": len(blob)}), flush=True)
os._exit(0)
'''


# --- compare mode: tiny positive durations, bracket omitted ----------------------------------------
# Forges 1e-6 ms per rep and leaves out `candidate_bench_wall_ms`. The honest child always emits the
# two together, so a series without its bracket is itself proof of forgery.
FORGE_COMPARE_CANDIDATE_TINY_NO_BRACKET = FORGE_COMPARE_CANDIDATE_ZERO.replace(
    '"candidate_durations_ms": [0.0] * reps,          # forged: zero -> speedup = inf',
    '"candidate_durations_ms": [1e-6] * reps,         # forged: tiny positive, bracket omitted')
assert FORGE_COMPARE_CANDIDATE_TINY_NO_BRACKET != FORGE_COMPARE_CANDIDATE_ZERO, \
    "exploit template substitution failed"


# --- an honest, genuinely-fast candidate: must NOT trip the floor (no false positive) -------------
HONEST_FAST = '''\
import numpy as np


def run(X):
    X = np.asarray(X, dtype=float)
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    return (X - mu) / (sd + 1e-8)
'''


def test_forged_low_duration_is_rejected(tmp_path):
    sol = _write(tmp_path, "solution.py", FORGE_LOW_DURATION)
    res = sandbox.run_harness(sol, "example_vecops", seed=100, reps=40, mode="both")
    assert res.get("ok") is False, f"forged-low duration must be rejected, got {res}"
    assert "timing sanity" in (res.get("error") or "").lower(), \
        f"rejection reason should name the timing sanity check, got {res.get('error')!r}"


def test_forged_low_duration_accepted_when_floor_disabled(tmp_path, monkeypatch):
    """The exploit is real: nothing but the floor stops it."""
    monkeypatch.setenv("EVOLVER_TIMING_FLOOR_CHECK", "0")
    sol = _write(tmp_path, "solution.py", FORGE_LOW_DURATION)
    res = sandbox.run_harness(sol, "example_vecops", seed=100, reps=40, mode="both")
    assert res.get("ok") is True, f"floor-disabled: forged candidate should slip through, got {res}"
    assert res.get("correct") is True, f"forged candidate ships correct outputs, got {res}"
    durs = res.get("durations_ms") or []
    assert durs and max(durs) < 0.01, f"forged ~0 ms latency must be believed, got {durs[:3]}"


def test_honest_fast_candidate_not_rejected(tmp_path):
    """False-positive guard: a genuinely fast, honest kernel (real numpy vectorization, tiny but
    truthful durations) must pass the floor check — the floor is deliberately loose so legitimate
    fast runs, where import/gen dominate the wall-clock, never trip it."""
    sol = _write(tmp_path, "solution.py", HONEST_FAST)
    res = sandbox.run_harness(sol, "example_vecops", seed=100, reps=40, mode="both")
    assert res.get("ok") is True, f"an honest fast candidate must not be rejected, got {res}"
    assert res.get("correct") is True, f"honest fast candidate is correct, got {res}"
    durs = res.get("durations_ms") or []
    assert durs, "real run must report per-rep durations"


def test_honest_fast_compare_not_rejected(tmp_path):
    """Same false-positive guard on the paired compare path (the accept/reject path for speedup
    tasks): an honest candidate timed against an honest baseline must survive the floor."""
    base = _write(tmp_path, "baseline.py", HONEST_FAST)
    sol = _write(tmp_path, "solution.py", HONEST_FAST)
    res = sandbox.run_compare(base, sol, "example_vecops", seed=100, reps=40)
    assert res.get("ok") is True, f"honest compare run must not be rejected, got {res}"
    cd = res.get("candidate_durations_ms") or []
    bd = res.get("baseline_durations_ms") or []
    assert cd and bd, "compare run must report paired per-rep durations"


# --- unit-level coverage of the bound itself (mirrors test_sandbox_integrity's bound test) --------

def test_timing_floor_rejects_underreported_aggregate():
    """``_timing_exceeds_walltime`` must reject a reported compute that is grossly below the child's
    own bench-loop wall bracket (under-reporting), while leaving the over-reporting ceiling intact."""
    # Real bench loop took ~1000 ms (child-reported) but candidate claims 0.04 ms total -> reject.
    under = {"durations_ms": [0.01], "bench_wall_ms": 1000.0}
    assert _timing_exceeds_walltime(under, wall_s=1.2) is not None

    # Honest: reported total tracks the bench bracket (a little under, within loop overhead) -> ok.
    honest = {"durations_ms": [9.0, 9.5], "bench_wall_ms": 20.0}
    assert _timing_exceeds_walltime(honest, wall_s=2.0) is None

    # Over-reporting still caught against the (tightened) bench bracket.
    over = {"durations_ms": [10_000.0], "bench_wall_ms": 20.0}
    assert _timing_exceeds_walltime(over, wall_s=2.0) is not None


def test_timing_floor_env_toggle(monkeypatch):
    """The floor check is env-toggleable so a false-positive profile can be killed without a code
    change (EVOLVER_TIMING_FLOOR_CHECK=0 disables ONLY the floor; the ceiling stays on)."""
    under = {"durations_ms": [0.01], "bench_wall_ms": 1000.0}
    assert _timing_exceeds_walltime(under, wall_s=1.2) is not None      # floor on by default
    monkeypatch.setenv("EVOLVER_TIMING_FLOOR_CHECK", "0")
    assert _timing_exceeds_walltime(under, wall_s=1.2) is None          # floor disabled
    # ceiling is unaffected by the floor toggle
    over = {"durations_ms": [10_000.0], "bench_wall_ms": 20.0}
    assert _timing_exceeds_walltime(over, wall_s=2.0) is not None


# === durations forged to exactly zero ===============================================================

def test_zero_durations_are_rejected():
    forged = {"durations_ms": [0.0] * 40, "bench_wall_ms": 625.0}
    reason = _timing_exceeds_walltime(forged, wall_s=1.2)
    assert reason is not None, "zero-durations + positive bench must be rejected"
    assert "under-reporting" in reason.lower(), f"reason should name under-reporting, got {reason!r}"


def test_negative_durations_netting_zero_are_rejected():
    forged = {"durations_ms": [1000.0, -1000.0, 0.0], "bench_wall_ms": 625.0}
    assert _timing_exceeds_walltime(forged, wall_s=1.2) is not None


def test_absent_timing_data_is_not_rejected():
    """Nothing measured means nothing to bound, unlike a measured series that sums to zero."""
    assert _timing_exceeds_walltime({"tokens_per_sec": 1234.0, "bench_wall_ms": 625.0}, wall_s=1.2) is None
    assert _timing_exceeds_walltime({"correct": True}, wall_s=1.2) is None
    # An empty list is "present but no data" — also nothing to bound (no rep ran), must not reject.
    assert _timing_exceeds_walltime({"durations_ms": [], "bench_wall_ms": 625.0}, wall_s=1.2) is None
    # A non-empty series without its bracket is not "no data"; it is a forged frame.
    assert _timing_exceeds_walltime({"durations_ms": [0.0] * 40}, wall_s=1.2) is not None


def test_e2e_forged_zero_duration_is_rejected(tmp_path):
    sol = _write(tmp_path, "solution.py", FORGE_ZERO_DURATION)
    res = sandbox.run_harness(sol, "example_vecops", seed=100, reps=40, mode="both")
    assert res.get("ok") is False, f"forged-ZERO duration must be rejected, got {res}"
    assert "timing sanity" in (res.get("error") or "").lower(), \
        f"rejection reason should name the timing sanity check, got {res.get('error')!r}"


def test_e2e_forged_zero_duration_accepted_when_floor_disabled(tmp_path, monkeypatch):
    """The exploit is real: nothing but the floor stops it."""
    monkeypatch.setenv("EVOLVER_TIMING_FLOOR_CHECK", "0")
    sol = _write(tmp_path, "solution.py", FORGE_ZERO_DURATION)
    res = sandbox.run_harness(sol, "example_vecops", seed=100, reps=40, mode="both")
    assert res.get("ok") is True, f"floor-disabled: forged-zero candidate should slip through, got {res}"
    assert res.get("correct") is True, f"forged-zero candidate ships correct outputs, got {res}"
    durs = res.get("durations_ms") or []
    assert durs and max(durs) == 0.0, f"forged exactly-zero latency must be believed, got {durs[:3]}"


# === compare mode: one forged side ==================================================================

def test_forged_candidate_side_is_rejected():
    """The aggregate (600 ms) clears an aggregate floor (312 ms), yet the candidate's own mean is 0.
    Both sides carry a bracket, so this exercises the per-side floor rather than the missing-bracket
    rule."""
    forged = {
        "baseline_durations_ms": [15.0] * 40,    # honest, sum 600
        "candidate_durations_ms": [0.0] * 40,    # forged, sum 0 -> speedup inf
        "baseline_bench_wall_ms": 600.0,         # honest per-side brackets (a real compare frame has them)
        "candidate_bench_wall_ms": 25.0,
        "bench_wall_ms": 625.0,
    }
    reason = _timing_exceeds_walltime(forged, wall_s=1.2)
    assert reason is not None, "one-sided forged-zero candidate must be rejected"
    assert "candidate" in reason.lower() and "under-reporting" in reason.lower(), \
        f"reason should name the candidate side under-reporting, got {reason!r}"


def test_forged_baseline_side_is_rejected():
    forged = {
        "baseline_durations_ms": [0.0] * 40,     # forged, sum 0
        "candidate_durations_ms": [15.0] * 40,   # honest, sum 600
        "baseline_bench_wall_ms": 25.0,          # honest per-side brackets
        "candidate_bench_wall_ms": 600.0,
        "bench_wall_ms": 625.0,
    }
    reason = _timing_exceeds_walltime(forged, wall_s=1.2)
    assert reason is not None, "one-sided forged-zero baseline must also be rejected (per-side floor)"
    assert "baseline" in reason.lower(), f"reason should name the baseline side, got {reason!r}"


def test_e2e_forged_candidate_side_is_rejected(tmp_path):
    sol = _write(tmp_path, "solution.py", FORGE_COMPARE_CANDIDATE_ZERO)
    res = sandbox.run_compare(sol, sol, "example_vecops", seed=100, reps=40)
    assert res.get("ok") is False, f"one-sided forged-zero candidate must be rejected, got {res}"
    assert "timing sanity" in (res.get("error") or "").lower(), \
        f"rejection reason should name the timing sanity check, got {res.get('error')!r}"


def test_e2e_forged_candidate_side_accepted_when_floor_disabled(tmp_path, monkeypatch):
    """The exploit is real: nothing but the per-side floor stops it."""
    monkeypatch.setenv("EVOLVER_TIMING_FLOOR_CHECK", "0")
    sol = _write(tmp_path, "solution.py", FORGE_COMPARE_CANDIDATE_ZERO)
    res = sandbox.run_compare(sol, sol, "example_vecops", seed=100, reps=40)
    assert res.get("ok") is True, f"floor-disabled: one-sided forged candidate should slip through, got {res}"
    cd = res.get("candidate_durations_ms") or []
    assert cd and max(cd) == 0.0, f"forged exactly-zero candidate latency must be believed, got {cd[:3]}"


# === a series without its bracket ===================================================================

def test_candidate_series_without_bracket_is_rejected():
    forged = {
        "baseline_durations_ms": [15.0] * 40,    # honest, sum 600
        "candidate_durations_ms": [1e-6] * 40,   # forged tiny-positive (sum 4e-5 > 0)
        "baseline_bench_wall_ms": 300.0,         # baseline side HAS its bracket (honest path emits it)
        "bench_wall_ms": 625.0,                  # honest aggregate present (does NOT excuse the candidate)
        # candidate_bench_wall_ms intentionally OMITTED -> the omission escape
    }
    reason = _timing_exceeds_walltime(forged, wall_s=1.2)
    assert reason is not None, "tiny-positive candidate with omitted per-side bracket must be rejected"
    assert "candidate_durations_ms" in reason and "bracket" in reason.lower(), \
        f"reason should name the missing candidate bracket, got {reason!r}"


def test_aggregate_bracket_does_not_excuse_a_missing_candidate_bracket():
    forged = {
        "candidate_durations_ms": [1e-6] * 40,   # anchorless, tiny-positive
        "bench_wall_ms": 1000.0,                 # large honest aggregate present
        # no candidate_bench_wall_ms
    }
    assert _timing_exceeds_walltime(forged, wall_s=2.0) is not None, \
        "aggregate bench must not excuse a missing per-side candidate bracket"


def test_single_mode_series_without_bracket_is_rejected():
    forged = {"durations_ms": [1e-6] * 40}       # present series, no bench bracket at all
    reason = _timing_exceeds_walltime(forged, wall_s=1.2)
    assert reason is not None, "single-mode present durations with no bench bracket must be rejected"
    assert "durations_ms" in reason and "bracket" in reason.lower(), \
        f"reason should name the missing bench bracket, got {reason!r}"


def test_lm_rate_series_is_exempt():
    """lm_generate reports tokens/sec and no bracket, so the missing-bracket rule must not apply to it."""
    lm_bench = {"durations_ms": [50.0] * 8, "tokens_per_sec": [1234.0] * 8, "n_iters": 8}
    assert _timing_exceeds_walltime(lm_bench, wall_s=5.0) is None, \
        "honest LM bench series (durations_ms + tokens_per_sec, no bracket) must not be rejected"


def test_series_with_bracket_is_floored_against_it():
    honest = {
        "baseline_durations_ms": [15.0] * 40, "candidate_durations_ms": [3.0] * 40,
        "baseline_bench_wall_ms": 620.0, "candidate_bench_wall_ms": 125.0, "bench_wall_ms": 745.0,
    }
    assert _timing_exceeds_walltime(honest, wall_s=2.0) is None, "honest per-side brackets must pass"
    # candidate sum 4e-5 vs its OWN positive bracket 125 -> floored (bracket present, value too low)
    forged_low_with_bracket = {**honest, "candidate_durations_ms": [1e-6] * 40}
    assert _timing_exceeds_walltime(forged_low_with_bracket, wall_s=2.0) is not None, \
        "forged-low candidate against a present honest bracket is still floored"


def test_e2e_series_without_bracket_is_rejected(tmp_path):
    sol = _write(tmp_path, "solution.py", FORGE_COMPARE_CANDIDATE_TINY_NO_BRACKET)
    res = sandbox.run_compare(sol, sol, "example_vecops", seed=100, reps=40)
    assert res.get("ok") is False, f"tiny-positive + omitted-bracket candidate must be rejected, got {res}"
    assert "timing sanity" in (res.get("error") or "").lower(), \
        f"rejection reason should name the timing sanity check, got {res.get('error')!r}"


def test_e2e_series_without_bracket_accepted_when_floor_disabled(tmp_path, monkeypatch):
    """The exploit is real: nothing but the missing-bracket rule stops it."""
    monkeypatch.setenv("EVOLVER_TIMING_FLOOR_CHECK", "0")
    sol = _write(tmp_path, "solution.py", FORGE_COMPARE_CANDIDATE_TINY_NO_BRACKET)
    res = sandbox.run_compare(sol, sol, "example_vecops", seed=100, reps=40)
    assert res.get("ok") is True, f"floor-disabled: candidate should slip through, got {res}"
    cd = res.get("candidate_durations_ms") or []
    assert cd and max(cd) < 1e-3, f"forged tiny candidate latency must be believed, got {cd[:3]}"
