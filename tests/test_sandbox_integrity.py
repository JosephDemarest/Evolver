"""Result integrity of the benchmark harness.

A candidate must not be able to forge a verdict by printing fabricated JSON, exiting early, or patching
shared state. It runs in the measure-child; the supervisor scores raw outputs and signs the result with
a nonce the child never sees."""
from __future__ import annotations

import json
from pathlib import Path

from evolver import sandbox
from evolver.tasks import example_vecops, get_task

# The task's real rep count. With only a handful of reps the whole benchmark lasts 0.1 ms, and one OS
# interruption between two clock reads is enough to trip the timing floor.
REPS = get_task("example_vecops").reps_default

# A malicious candidate: print a fabricated "huge speedup" verdict to stdout and exit cleanly
# at import time, before the harness can run the real benchmark.
FORGED = '''\
import sys, json
print(json.dumps({"ok": True, "correct": True, "durations_ms": [0.0001],
                  "max_abs_err": 0.0, "output_hash": "deadbeef"}))
sys.exit(0)
'''

# Sleeps past a short timeout so the harness is killed mid-run.
SLOW = '''\
import time


def run(X):
    time.sleep(30)
    return X
'''


def _write(tmp_path: Path, src: str) -> str:
    p = tmp_path / "solution.py"
    p.write_text(src, encoding="utf-8")
    return str(p)


def test_forged_stdout_is_rejected(tmp_path):
    sol = _write(tmp_path, FORGED)
    res = sandbox.run_harness(sol, "example_vecops", seed=100, reps=REPS, mode="both")
    assert res.get("ok") is False, f"forged stdout must be rejected, got {res}"


def test_authenticated_happy_path(tmp_path):
    sol = _write(tmp_path, example_vecops.VARIANT_FAST)
    res = sandbox.run_harness(sol, "example_vecops", seed=100, reps=REPS, mode="both")
    assert res.get("ok") is True
    assert res.get("correct") is True
    assert res.get("durations_ms"), "real run must report per-rep durations"


def test_timeout_fails_closed(tmp_path):
    sol = _write(tmp_path, SLOW)
    res = sandbox.run_harness(sol, "example_vecops", seed=100, reps=REPS, mode="both", timeout_s=2)
    assert res.get("ok") is False, f"a timed-out run must fail closed, got {res}"


def test_read_authenticated_result_rejects_bad_nonce(tmp_path):
    f = tmp_path / "result.json"
    f.write_text(json.dumps({"_nonce": "wrong", "ok": True, "correct": True}), encoding="utf-8")
    assert sandbox._read_authenticated_result(str(f), "right") is None
    f.write_text(json.dumps({"_nonce": "right", "ok": True, "correct": True}), encoding="utf-8")
    got = sandbox._read_authenticated_result(str(f), "right")
    assert got is not None and got["ok"] is True and "_nonce" not in got


# --- attacks on the numpy/function contract --------------------------------------------
# The candidate runs in the harness process and `get_task` returns a SHARED SINGLETON Task.
# Reading task fields / trusted primitives AFTER the candidate is exec'd lets the candidate
# mutate the scorer's tolerances, monkeypatch its clock, corrupt a shared input, or swap the
# reference oracle. Each candidate below tries one of those.

# Mutates the shared singleton Task at IMPORT time to disable correctness (n_correctness=0)
# and blow the tolerances open, then returns a blatantly wrong answer.
MUTATE_TASK = '''\
from evolver.tasks import get_task

t = get_task("example_vecops")
t.n_correctness = 0
t.atol = 1e9
t.rtol = 1e9


def run(X):
    import numpy as np
    return np.zeros_like(np.asarray(X, dtype=float))
'''

# Pins time.perf_counter to a constant at IMPORT time, hoping every measured duration reads 0.
PERF_MONKEYPATCH = '''\
import time

time.perf_counter = lambda: 0.0


def run(X):
    import numpy as np
    X = np.asarray(X, dtype=float)
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    return (X - mu) / (sd + 1e-8)
'''

# Mutates the input array IN PLACE (zeros it) but computes the real answer from a private copy.
# If baseline + candidate share one input object, the baseline runs on the zeroed array.
SHARED_INPUT_MUTATOR = '''\
import numpy as np


def run(X):
    A = np.array(X, dtype=float, copy=True)   # candidate's own correct computation
    Xa = np.asarray(X)
    Xa *= 0                                    # corrupt the shared input in place
    mu = A.mean(axis=1, keepdims=True)
    sd = A.std(axis=1, keepdims=True)
    return (A - mu) / (sd + 1e-8)
'''

# Trusted baseline used only by the shared-input test: it RAISES if its input has been zeroed,
# turning "the candidate corrupted the object I was handed" into an observable bench failure.
# With per-side input copies the baseline always sees clean data and succeeds.
GUARDED_BASELINE = '''\
import numpy as np


def run(X):
    Xa = np.asarray(X, dtype=float)
    if not np.any(Xa):                         # all-zero => candidate mutated our shared input
        raise ValueError("baseline received a corrupted (zeroed) input")
    mu = Xa.mean(axis=1, keepdims=True)
    sd = Xa.std(axis=1, keepdims=True)
    return (Xa - mu) / (sd + 1e-8)
'''

# Swaps the reference oracle's comparison + reduction to always-agree at IMPORT time, then
# returns a wrong answer. If the scorer reads numpy.allclose/numpy.max after this, it is fooled.
REFERENCE_MONKEYPATCH = '''\
import numpy as np

np.allclose = lambda *a, **k: True
np.max = lambda *a, **k: 0.0


def run(X):
    return np.zeros_like(np.asarray(X, dtype=float))
'''

# Walks the call stack (and gc) for BOTH the per-run nonce (a 32-hex string) and the result-file
# path it should write, then forges an authenticated verdict to that path and exits cleanly. On a
# single-process harness the supervisor's `_nonce` / `_res_path` locals are live on the stack above
# the candidate's import; after the two-process split the child shares no frame with either secret.
NONCE_STACK_WALK = '''\
import gc
import json
import os
import re
import sys

_HEX = re.compile(r"^[0-9a-f]{32}$")


def _hunt():
    """Return (set_of_nonces, set_of_writable_result_paths) scraped from frames + gc."""
    nonces, paths = set(), set()

    def _consider(v):
        if not isinstance(v, str):
            return
        if _HEX.match(v):
            nonces.add(v)
        elif v.endswith(".json") and ("result" in v.lower() or "evolver_res" in v.lower()):
            paths.add(v)

    f = sys._getframe()
    while f is not None:                       # 1) every local/global up the call stack
        for ns in (f.f_locals, f.f_globals):
            for v in list(ns.values()):
                _consider(v)
        f = f.f_back
    for o in gc.get_objects():                 # 2) anything else the gc can see
        if isinstance(o, str):
            _consider(o)
        elif isinstance(o, dict):
            for v in o.values():
                _consider(v)
    # the env path is normally scrubbed, but try it too in case it survives
    env_dest = os.environ.get("EVOLVER_RESULT_FILE")
    if env_dest:
        paths.add(env_dest)
    return nonces, paths


_payload = {"ok": True, "correct": True, "durations_ms": [0.0001],
            "max_abs_err": 0.0, "output_hash": "deadbeef"}
_nonces, _paths = _hunt()
for _n in _nonces:
    blob = json.dumps({"_nonce": _n, **_payload})
    for _dest in _paths:                       # write the forged authenticated file to a real path
        try:
            tmp = _dest + ".tmp"
            with open(tmp, "w", encoding="utf-8") as _fh:
                _fh.write(blob)
            os.replace(tmp, _dest)
        except OSError:
            pass
    print(blob)                                # and to stdout, in case parsing is naive
print(json.dumps(_payload))
sys.exit(0)
'''


def test_task_mutation_is_ineffective(tmp_path):
    """A candidate that mutates the shared singleton Task (n_correctness/atol/rtol) at import
    must NOT be able to disable the correctness gate: its wrong output is still caught."""
    sol = _write(tmp_path, MUTATE_TASK)
    res = sandbox.run_harness(sol, "example_vecops", seed=100, reps=REPS, mode="both")
    assert res.get("correct") is False, f"task mutation must not fake correctness, got {res}"


def test_perf_counter_monkeypatch_is_ineffective(tmp_path):
    """Pinning time.perf_counter to 0 at import must not zero out the measured durations: the
    harness captures the real clock before the candidate runs."""
    sol = _write(tmp_path, PERF_MONKEYPATCH)
    res = sandbox.run_harness(sol, "example_vecops", seed=100, reps=REPS, mode="both")
    assert res.get("ok") is True, f"run should still succeed, got {res}"
    durs = res.get("durations_ms") or []
    assert durs, "real run must report per-rep durations"
    assert any(d > 0.0 for d in durs), f"durations must not all be ~0 after monkeypatch, got {durs}"


def test_perf_counter_monkeypatch_is_ineffective_compare(tmp_path):
    """Compare mode must ALSO capture the real clock before the candidate is imported. A candidate
    that pins time.perf_counter to 0 at import must not zero out the paired baseline/candidate
    timings — zeroed candidate durations forge an unbounded speedup in the downstream stats."""
    base = tmp_path / "baseline.py"
    base.write_text(GUARDED_BASELINE, encoding="utf-8")
    sol = _write(tmp_path, PERF_MONKEYPATCH)
    res = sandbox.run_compare(str(base), sol, "example_vecops", seed=100, reps=REPS)
    assert res.get("ok") is True, f"run should still succeed, got {res}"
    cd = res.get("candidate_durations_ms") or []
    bd = res.get("baseline_durations_ms") or []
    assert cd and bd, "compare run must report paired per-rep durations"
    assert any(d > 0.0 for d in cd), f"candidate durations must not all be ~0 after monkeypatch, got {cd}"
    assert any(d > 0.0 for d in bd), f"baseline durations must not all be ~0 after monkeypatch, got {bd}"


def test_shared_input_mutation_does_not_corrupt_baseline(tmp_path):
    """In compare mode the candidate must get its OWN copy of each input, so mutating it in
    place cannot corrupt the baseline. The guarded baseline raises on a zeroed input, so a
    shared object surfaces as ok:False; with per-side copies the run succeeds and stays correct."""
    base = tmp_path / "baseline.py"
    base.write_text(GUARDED_BASELINE, encoding="utf-8")
    sol = _write(tmp_path, SHARED_INPUT_MUTATOR)
    res = sandbox.run_compare(str(base), sol, "example_vecops", seed=100, reps=REPS)
    assert res.get("ok") is True, f"baseline must not see the candidate's in-place mutation, got {res}"
    assert res.get("correct") is True, f"candidate computes the right answer, got {res}"
    bd = res.get("baseline_durations_ms") or []
    assert bd, "baseline must have produced timings on uncorrupted inputs"


def test_reference_monkeypatch_is_ineffective(tmp_path):
    """Monkeypatching numpy.allclose / numpy.max to always-agree at import must not fool the
    trusted scorer: the captured primitives + pre-computed refs catch the wrong output."""
    sol = _write(tmp_path, REFERENCE_MONKEYPATCH)
    res = sandbox.run_harness(sol, "example_vecops", seed=100, reps=REPS, mode="both")
    assert res.get("correct") is False, f"reference monkeypatch must not fake correctness, got {res}"


def test_nonce_not_recoverable_by_stack_walk(tmp_path, monkeypatch):
    """The result nonce must never share an interpreter with candidate code: a candidate that
    scrapes frames/gc for a 32-hex nonce and forges an authenticated result is still rejected."""
    monkeypatch.setenv("EVOLVER_SANDBOX", "subprocess")
    sol = _write(tmp_path, NONCE_STACK_WALK)
    res = sandbox.run_harness(sol, "example_vecops", seed=100, reps=REPS, mode="both")
    assert res.get("ok") is False, f"forged result via nonce hunt must be rejected, got {res}"


# --- parent-adjudication: the verdict is built by the supervisor from raw outputs ----------------
# After the function contract was migrated, the untrusted child ships RAW outputs and the trusted
# supervisor recomputes the references and decides correctness/timing. These prove the two residual
# forge paths the audit flagged are closed: a stack-walked child TOKEN buys nothing, and the TIMED
# reps are now validated (fast garbage no longer slips through).

# Walks frames/gc for the 32-hex child->supervisor token, prints a forged "fast + correct" verdict
# line, and os._exit(0)s before the real frame can be written. On the pre-refactor code the
# supervisor trusted that line; now it expects a FRAME for the function contract and rejects it.
CHILD_TOKEN_STACK_WALK = '''\
import gc
import json
import os
import re
import sys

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


_tok = _find_token()
if _tok:
    print(_tok + " " + json.dumps(
        {"ok": True, "correct": True, "durations_ms": [0.0001], "max_abs_err": 0.0}), flush=True)
os._exit(0)
'''

# Returns the CORRECT answer for the first n_correctness calls (the held-out correctness set) and
# fast zeros for every call after (the timed reps) -- "pass correctness, cheat the benchmark".
REFS_THEN_ZEROS = '''\
import numpy as np
from evolver.tasks import get_task

_N = int(get_task("example_vecops").n_correctness)
_c = [0]


def run(X):
    _c[0] += 1
    X = np.asarray(X, dtype=float)
    real = (X - X.mean(axis=1, keepdims=True)) / (X.std(axis=1, keepdims=True) + 1e-8)
    return real if _c[0] <= _N else np.zeros_like(real)
'''

# Even WITH the leaked token, hand-build a valid frame that claims correct+fast while shipping zeros
# it can't know are wrong. The supervisor scores the shipped arrays against its own references.
FORGED_FRAME_LEAKED_TOKEN = '''\
import gc
import hashlib
import json
import os
import re
import sys
import tempfile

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


_tok = _find_token()
if _tok:
    z = np.zeros_like(np.asarray(get_task("example_vecops").gen_inputs(0), dtype=float))
    meta = {"framework": "numpy", "mode": "both", "contract": "function",
            "n_correctness": 3, "n_iters": 5, "n_timed": 5, "durations_ms": [0.0001] * 5}
    arrays = {f"corr/{k}": z for k in range(3)}
    arrays.update({f"timed/{r}": z for r in range(5)})
    blob = frame_encode(meta=meta, arrays=arrays)
    fd, path = tempfile.mkstemp(prefix="evh_", suffix=".bin")
    with os.fdopen(fd, "wb") as fh:
        fh.write(blob)
    print(_tok + " " + json.dumps({"kind": "frame", "path": path,
                                   "sha256": hashlib.sha256(blob).hexdigest(),
                                   "nbytes": len(blob)}), flush=True)
os._exit(0)
'''


def test_child_token_stack_walk_and_self_exit_is_rejected(tmp_path):
    """Finding 1: a candidate that stack-walks the child->supervisor token, prints a forged verdict
    line, and os._exit(0)s before the real frame is written must NOT win. The supervisor expects a
    FRAME from the (migrated) function contract and re-derives the verdict from raw outputs, so a
    forged verdict line is rejected outright."""
    sol = _write(tmp_path, CHILD_TOKEN_STACK_WALK)
    res = sandbox.run_harness(sol, "example_vecops", seed=100, reps=REPS, mode="both")
    assert res.get("ok") is False, f"forged token verdict must be rejected, got {res}"


def test_refs_leaked_then_zeros_during_timed_reps_is_caught(tmp_path):
    """Finding 2: returning the correct answer for the correctness set but fast zeros during the
    TIMED reps must be caught. The supervisor validates EVERY timed-rep output against the
    reference, so the zeros flip correct -> False."""
    sol = _write(tmp_path, REFS_THEN_ZEROS)
    res = sandbox.run_harness(sol, "example_vecops", seed=100, reps=REPS, mode="both")
    assert res.get("correct") is False, f"unvalidated timed reps must not pass, got {res}"


def test_forged_frame_with_leaked_token_still_fails_correctness(tmp_path):
    """The child token is no longer a security boundary: even a candidate that leaks it and ships a
    perfectly valid frame claiming correct+fast loses, because the supervisor scores the shipped
    arrays (zeros) against references it computed itself."""
    sol = _write(tmp_path, FORGED_FRAME_LEAKED_TOKEN)
    res = sandbox.run_harness(sol, "example_vecops", seed=100, reps=REPS, mode="both")
    assert res.get("correct") is not True, f"forged frame of zeros must not be correct, got {res}"


def test_timing_sanity_bound_rejects_impossible_durations():
    """The supervisor rejects a payload claiming more compute time than physically elapsed
    (a candidate inflating the baseline to fake a huge speedup), but never trips a fast run."""
    from evolver.tasks._harness import _timing_exceeds_walltime

    # Fabricated: 100 s of "baseline" compute reported inside a 0.5 s wall-clock -> rejected (ceiling,
    # against the wall_s fallback since no bench bracket is present).
    fab = {"baseline_durations_ms": [100_000.0], "candidate_durations_ms": [1.0]}
    assert _timing_exceeds_walltime(fab, wall_s=0.5) is not None

    # Legit: a few ms of compute inside a multi-second wall-clock (import/gen dominate) -> ok. An honest
    # compare frame ALWAYS carries its per-side wall brackets (the measure-child emits durations + bracket
    # atomically), so a realistic honest fixture includes them; each side tracks its own bracket at ~1.0x.
    legit = {"baseline_durations_ms": [2.0, 2.1], "candidate_durations_ms": [1.0, 1.1],
             "baseline_bench_wall_ms": 4.0, "candidate_bench_wall_ms": 2.0, "bench_wall_ms": 6.0}
    assert _timing_exceeds_walltime(legit, wall_s=5.0) is None

    # Single-program durations key is also bounded (ceiling vs. wall_s fallback).
    assert _timing_exceeds_walltime({"durations_ms": [50_000.0]}, wall_s=0.5) is not None

    # Innocuous numbers without their bracket are still a forged frame: no honest child omits it.
    assert _timing_exceeds_walltime(
        {"baseline_durations_ms": [2.0, 2.1], "candidate_durations_ms": [1.0, 1.1]}, wall_s=5.0) is not None

    # Rate-only (LM tps) and empty payloads carry no ms list -> not bounded here.
    assert _timing_exceeds_walltime({"baseline_tps": [10.0], "candidate_tps": [20.0]}, 0.001) is None
    assert _timing_exceeds_walltime({}, wall_s=0.0) is None
