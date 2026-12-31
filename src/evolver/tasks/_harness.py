"""In-sandbox benchmark harness — runs in an isolated subprocess.

Loads the candidate `solution.py` BY PATH (never importing it into the parent),
generates inputs from the given seed, checks correctness against the
trusted reference, and times `run` over N reps on fresh inputs. Emits ONE JSON
line of raw measurements; the trusted parent computes the verdict.

Two-process split (security): the entrypoint `main()` is a TRUSTED SUPERVISOR that
owns the parent's result nonce/path but never imports a task or exec's candidate
code. It spawns an UNTRUSTED measure-child (`--measure-child`) — with the result
nonce/path ABSENT from its environment — that does all measurement and reports the
result back over stdout, authenticated with a separate per-run child token. The
supervisor validates that line, attaches the real nonce, and writes the authenticated
file. So the result nonce never shares an interpreter with candidate code: a candidate
cannot stack-walk it (it lives in a different process) and forge an accepted verdict.

Every measure-child follows CAPTURE-BEFORE-EXEC ordering: snapshot the (shared, mutable) Task
and bind the clocks and CUDA primitives to locals before the candidate is exec'd, so import-time
mutation of the Task or monkeypatching of np/torch/time can only change the candidate's own
(then-wrong) output.

KNOWN GAP: the child generates the inputs, so the seed is visible to candidate code. A candidate
can precompute every answer at import and serve them from a cache. See docs/ARCHITECTURE.md
("Threat model") and tests/test_known_gaps.py.

Two framework paths:
  - numpy  : CPU; np.allclose correctness, perf_counter timing.
  - torch  : GPU-capable; torch.allclose correctness, and timing with
             cuda.synchronize + CUDA events (true device time) on CUDA, else
             perf_counter on CPU. Device is resolved once and reported.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import secrets
import subprocess
import sys
import time
from types import SimpleNamespace

# --- timing sanity check --------------------------------------------------------------------------
# The child times itself, so the supervisor bounds what it reports, in both directions:
#
#   ceiling  sum of all reported durations <= wall bracket * CEIL       (a faked-slow baseline)
#   floor    each side's reported sum      >= its own bracket * FLOOR   (a forged-fast candidate)
#
# The wall bracket (`*_bench_wall_ms`) is a second clock read around exactly the same timed calls, so
# an honest run sits near 1.0x regardless of how expensive input generation is. The floor is per side
# because the acceptance test reads the candidate's durations on their own: an aggregate floor would
# let an honest baseline hide a forged candidate. A duration series that arrives without its bracket
# is rejected, since the honest child always emits the two together.
#
# What this does not catch: a child that forges its bracket consistently with its durations. That
# needs a clock the supervisor owns. The multipliers are overridable via EVOLVER_TIMING_*.
_TIMING_CEIL_BENCH_MULT = 1.25   # against the bench bracket (same spans, independent reads)
_TIMING_CEIL_WALL_MULT = 1.5     # against the child's total runtime, when no bracket is reported
_TIMING_FLOOR_MULT = 0.5         # 2x headroom below an honest run


def _env_float(name: str, default: float) -> float:
    """Read a positive float tuning constant from the environment, falling back on any parse error or
    non-positive value (a malformed override must never silently disable a sanity bound)."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return default
    return v if v > 0.0 else default


def _floor_check_enabled() -> bool:
    """The under-reporting FLOOR is on by default; EVOLVER_TIMING_FLOOR_CHECK in {0,false,no,off}
    disables ONLY the floor (the over-reporting ceiling always stays on)."""
    return os.environ.get("EVOLVER_TIMING_FLOOR_CHECK", "1").strip().lower() not in ("0", "false", "no", "off")


def _load_run(path: str):
    spec = importlib.util.spec_from_file_location("candidate_solution", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod.run


def _snapshot_task(task) -> SimpleNamespace:
    """Freeze the Task fields the scorer reads into an immutable-by-convention namespace.

    `get_task()` returns a SHARED SINGLETON Task that lives in this process; the candidate
    runs here too and could mutate it (e.g. zero `n_correctness`, blow `atol`/`rtol` open) at
    import time to disable the gates. Callers snapshot BEFORE exec'ing the candidate and then
    read only the snapshot — never `task.*` — so post-exec mutation has nothing to grab onto.
    """
    return SimpleNamespace(
        n_correctness=task.n_correctness,
        atol=task.atol,
        rtol=task.rtol,
        warmup=task.warmup,
        gen_inputs=task.gen_inputs,
        reference=task.reference,
        framework=getattr(task, "framework", "numpy"),
        device=getattr(task, "device", "auto"),
    )


def _copy_input(x):
    """Return an independent copy of one benchmark input so two callers can't share state.

    ndarray -> .copy(), torch.Tensor -> .clone(), anything else -> copy.deepcopy. Used to hand
    the baseline and the candidate SEPARATE objects, so an in-place mutation by one side cannot
    corrupt the other's input (and the copy happens outside the timed region, so it is free)."""
    cp = getattr(x, "copy", None)               # numpy ndarray (and most array-likes)
    if callable(cp):
        try:
            return x.copy()
        except TypeError:
            pass
    cl = getattr(x, "clone", None)              # torch.Tensor
    if callable(cl):
        return x.clone()
    return copy.deepcopy(x)


def _to_cpu_array(x):
    """Normalize one candidate/reference output to a CPU numpy array for the frame + comparison.

    Used OUTSIDE any timed region (the conversion cost is never charged to a measurement). A torch
    tensor becomes a detached float32 CPU array (matching the old `_to_cmp` compare dtype); a numpy/
    array-like becomes a contiguous float64 array. Only these plain numeric buffers cross the
    child->supervisor boundary, so the supervisor never executes candidate-controlled code to read
    the output."""
    import numpy as np
    if hasattr(x, "detach") and hasattr(x, "cpu"):          # torch.Tensor (without importing torch)
        t = x.detach().to("cpu").contiguous()
        if hasattr(t, "is_floating_point") and not t.is_floating_point():
            return np.ascontiguousarray(t.numpy())          # preserve int/bool token-ids exactly
        return np.ascontiguousarray(t.float().numpy())      # floats -> float32 (the compare dtype)
    return np.ascontiguousarray(np.asarray(x, dtype=float))


def _child_run_function(task, a):
    """UNTRUSTED measure-child, function contract (numpy OR torch), single solution. Runs the
    candidate `run(X)` on held-out correctness inputs AND fresh per-rep benchmark inputs, capturing
    every RAW output + self-measured per-rep durations. Builds NO verdict: the trusted supervisor
    recomputes the references and decides correctness/timing, so a candidate that stack-walks this
    process finds no reference, token, or verdict to forge. Returns ('frame', meta, arrays).

    The task snapshot and clocks are bound before exec, but nothing here is trusted either way: a
    candidate that controls this process can only ship outputs the supervisor re-checks."""
    snap = _snapshot_task(task)
    fw = snap.framework
    meta: dict = {"framework": fw, "mode": a.mode, "contract": "function"}
    arrays: dict = {}
    _perf = time.perf_counter
    # Second clock for the wall bracket. perf_counter, not monotonic: monotonic ticks every ~15 ms on
    # Windows and can't bracket a sub-ms call.
    _wall = time.perf_counter
    use_cuda = False
    # Bound before exec for the same reason as the clocks: a live `torch.cuda.Event` lookup in the
    # timed loop would pick up a candidate's `torch.cuda.Event = Bogus` and report ~0 ms.
    _cuda_sync = _cuda_event = None
    if fw == "torch":
        import torch
        dev = snap.device
        if dev == "auto":
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        os.environ["EVOLVER_DEVICE"] = dev                       # gen_inputs/reference read this
        use_cuda = dev == "cuda"
        _cuda_sync = torch.cuda.synchronize                      # captured pre-exec (see above)
        _cuda_event = torch.cuda.Event
        meta["device"] = dev

    try:
        run = _load_run(a.solution)                              # UNTRUSTED: exec'd only now
    except Exception as e:
        meta["load_error"] = f"load failed: {e}"
        return ("frame", meta, arrays)

    if a.mode in ("both", "correctness"):
        got = 0
        try:
            for k in range(snap.n_correctness):
                X = snap.gen_inputs(a.seed + 1000 + k)           # held-out seed range
                arrays[f"corr/{k}"] = _to_cpu_array(run(X))
                got = k + 1
        except Exception as e:
            meta["correctness_error"] = f"correctness raised: {e}"
        meta["n_correctness"] = got

    if a.mode in ("both", "bench"):
        durations: list = []
        bench_wall_ms = 0.0          # harness-owned wall total over the SAME timed calls (floor anchor)
        got = 0
        try:
            warm = snap.gen_inputs(a.seed)
            for _ in range(snap.warmup):
                run(warm)
            if use_cuda:
                _cuda_sync()                                     # captured-before-exec CUDA callables
            for r in range(a.reps):
                X = snap.gen_inputs(a.seed + r)                  # fresh input per rep (NOT in the wall bracket)
                if use_cuda:
                    _cuda_sync()
                    s_ev = _cuda_event(enable_timing=True)
                    e_ev = _cuda_event(enable_timing=True)
                    w0 = _wall(); s_ev.record(); out = run(X); e_ev.record()
                    _cuda_sync()
                    bench_wall_ms += (_wall() - w0) * 1000.0
                    durations.append(s_ev.elapsed_time(e_ev))    # true device ms
                else:
                    w0 = _wall(); t0 = _perf(); out = run(X)
                    durations.append((_perf() - t0) * 1000.0)
                    bench_wall_ms += (_wall() - w0) * 1000.0
                arrays[f"timed/{r}"] = _to_cpu_array(out)        # capture OUTSIDE the timed region
                got = r + 1
        except Exception as e:
            meta["bench_error"] = f"bench raised: {e}"
        meta["bench_wall_ms"] = bench_wall_ms                    # supervisor floors summed durations vs. this
        meta["durations_ms"] = durations
        meta["n_iters"] = len(durations)
        meta["n_timed"] = got
    return ("frame", meta, arrays)


def _module_setup(task):
    """exec the TRUSTED problem_src -> (Model, get_inputs, get_init, device, use_cuda, dev). Safe to
    run in the supervisor: the problem is trusted; only ModelNew is candidate code."""
    import torch
    dev = task.device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.environ["EVOLVER_DEVICE"] = dev
    pns: dict = {}
    exec(compile(task.problem_src, "<problem>", "exec"), pns)
    return (pns["Model"], pns["get_inputs"], pns.get("get_init_inputs", lambda: []),
            torch.device(dev), dev == "cuda", dev)


def _module_load_new(path, get_init, ref_m, device):
    """Build the candidate ModelNew (UNTRUSTED) with the reference's weights, so only its forward
    differs from the reference. Runs only in the measure-child."""
    import torch
    ns: dict = {}
    with open(path, encoding="utf-8") as fh:
        exec(compile(fh.read(), "<solution>", "exec"), ns)
    torch.manual_seed(0)
    m = ns["ModelNew"](*get_init()).to(device).eval()
    try:
        m.load_state_dict(ref_m.state_dict())
    except Exception:
        pass
    return m


def _child_run_module(task, a):
    """UNTRUSTED measure-child, KernelBench module contract, single solution. Builds the candidate
    ModelNew (reference weights), runs it on held-out correctness inputs + fresh per-rep benchmark
    inputs, and ships every RAW output + self-measured durations. Builds NO verdict — the supervisor
    rebuilds the reference Model and decides. Returns ('frame', meta, arrays).

    All inputs are pre-generated from their own seeds BEFORE the
    candidate is exec'd, so an import-time torch monkeypatch can't corrupt the input stream — and the
    supervisor regenerates the same seeded inputs independently anyway."""
    import torch
    _perf = time.perf_counter
    _wall = time.perf_counter                  # all four bound before exec; see _child_run_function
    _cuda_sync = torch.cuda.synchronize
    _cuda_event = torch.cuda.Event
    meta: dict = {"framework": "torch", "mode": a.mode, "contract": "module"}
    arrays: dict = {}
    try:
        Model, get_inputs, get_init, device, use_cuda, dev = _module_setup(task)
    except Exception as e:
        meta["load_error"] = f"problem load failed: {e}"
        return ("frame", meta, arrays)
    meta["device"] = dev

    def to_dev(xs):
        return [t.to(device) if torch.is_tensor(t) else t for t in xs]

    torch.manual_seed(0)
    ref_m = Model(*get_init()).to(device).eval()        # weight source only (no ref OUTPUTS here)

    corr_inputs = []
    if a.mode in ("both", "correctness"):
        for k in range(task.n_correctness):
            torch.manual_seed(a.seed + 1000 + k)         # held-out seeds
            corr_inputs.append(to_dev(get_inputs()))
    bench_inputs = []
    if a.mode in ("both", "bench"):
        for r in range(a.reps):
            torch.manual_seed(a.seed + r)
            bench_inputs.append(to_dev(get_inputs()))

    try:
        new_m = _module_load_new(a.solution, get_init, ref_m, device)   # UNTRUSTED: exec'd only now
    except Exception as e:
        meta["load_error"] = f"solution load failed: {e}"
        return ("frame", meta, arrays)

    if a.mode in ("both", "correctness"):
        got = 0
        try:
            with torch.no_grad():
                for k, xs in enumerate(corr_inputs):
                    arrays[f"corr/{k}"] = _to_cpu_array(new_m(*xs))
                    got = k + 1
        except Exception as e:
            meta["correctness_error"] = f"correctness raised: {e}"
        meta["n_correctness"] = got

    if a.mode in ("both", "bench"):
        durations: list = []
        bench_wall_ms = 0.0          # harness-owned wall total over the SAME timed calls (floor anchor)
        got = 0
        try:
            with torch.no_grad():
                for _ in range(task.warmup):
                    new_m(*bench_inputs[0])
                if use_cuda:
                    _cuda_sync()                                 # captured-before-exec CUDA callables
                for r, xs in enumerate(bench_inputs):
                    if use_cuda:
                        _cuda_sync()
                        s = _cuda_event(enable_timing=True)
                        e = _cuda_event(enable_timing=True)
                        w0 = _wall(); s.record(); out = new_m(*xs); e.record()
                        _cuda_sync()
                        bench_wall_ms += (_wall() - w0) * 1000.0
                        durations.append(s.elapsed_time(e))
                    else:
                        w0 = _wall(); t0 = _perf(); out = new_m(*xs)
                        durations.append((_perf() - t0) * 1000.0)
                        bench_wall_ms += (_wall() - w0) * 1000.0
                    arrays[f"timed/{r}"] = _to_cpu_array(out)    # capture OUTSIDE the timed region
                    got = r + 1
        except Exception as e:
            meta["bench_error"] = f"bench raised: {e}"
        meta["bench_wall_ms"] = bench_wall_ms                    # supervisor floors summed durations vs. this
        meta["durations_ms"] = durations
        meta["n_iters"] = len(durations)
        meta["n_timed"] = got
    return ("frame", meta, arrays)


def _paired_time(cb, cc, gen, warmup, reps, seed0, use_cuda, torch_mode, perf, wall,
                 cuda_event=None, cuda_sync=None):
    """Time baseline (cb) and candidate (cc) PAIRED, in this one process, on EQUIVALENT fresh input
    each rep. Pairing in-process cancels the between-process offset that makes separate-subprocess
    timing unreliable for fast kernels (KernelBench's method). The ORDER (which side runs first)
    alternates each rep — baseline-first on even reps, candidate-first on odd — so systematic drift
    (cache warmup, thermal throttling) can't bias one side; bd[r]/cd[r] stay paired (same seed).

    Each side gets its OWN independent copy of the rep's input (`xb`, `xc`), made OUTSIDE the timed
    region: an in-place mutation by one (untrusted) side then cannot corrupt the other's input, and
    the copy cost is never charged to either timing. The candidate's raw output per rep is also
    retained (its return value, already produced during the timed call — storing the reference is
    free and outside the measurement) so the supervisor can validate every timed rep. Returns
    (baseline_durations_ms, candidate_durations_ms, candidate_outputs,
    (baseline_bench_wall_ms, candidate_bench_wall_ms)).

    `perf`/`wall`/`cuda_event`/`cuda_sync` are bound by the caller before the candidate is exec'd and
    passed in, so nothing in the timed region looks up an attribute the candidate could have patched.
    `wall` brackets the same calls `perf` times, accumulated per side for the supervisor's floor."""
    _copy = _copy_input
    ctx = None
    if torch_mode:
        import torch
        ctx = torch.no_grad()
        ctx.__enter__()
    bench = {"b": 0.0, "c": 0.0}   # wall bracket per side: baseline, candidate
    try:
        for _ in range(warmup):
            cb(_copy(gen(seed0))); cc(_copy(gen(seed0)))
        if use_cuda:
            cuda_sync()                        # captured-before-exec CUDA callable (see docstring)

        def _t(fn, x, side):
            """Return (elapsed_ms, output) for fn(x), charging `side`'s wall bracket."""
            if use_cuda:
                cuda_sync()
                s = cuda_event(enable_timing=True)
                e = cuda_event(enable_timing=True)
                w0 = wall(); s.record(); out = fn(x); e.record()
                cuda_sync()
                bench[side] += (wall() - w0) * 1000.0
                return s.elapsed_time(e), out
            w0 = wall(); t0 = perf()
            out = fn(x)
            ms = (perf() - t0) * 1000.0
            bench[side] += (wall() - w0) * 1000.0
            return ms, out

        bd, cd, cand_outs = [], [], [None] * reps
        for r in range(reps):
            x = gen(seed0 + r)
            xb, xc = _copy(x), _copy(x)   # independent copies made outside the timed region
            if r % 2 == 0:          # alternate execution order each rep (pairing is unaffected)
                tb, _ = _t(cb, xb, "b"); bd.append(tb)
                tc, oc = _t(cc, xc, "c"); cd.append(tc); cand_outs[r] = oc
            else:
                tc, oc = _t(cc, xc, "c"); cd.append(tc); cand_outs[r] = oc
                tb, _ = _t(cb, xb, "b"); bd.append(tb)
        return bd, cd, cand_outs, (bench["b"], bench["c"])
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)


def _child_compare_function(task, a):
    """UNTRUSTED measure-child, function contract compare mode: paired baseline-vs-candidate timing
    plus the candidate's RAW outputs for the correctness set AND every timed rep. Ships candidate
    outputs only (the baseline is the speed reference, not correctness-checked, exactly as before).
    Builds NO verdict: the supervisor recomputes references, validates the candidate, and decides.
    Per-side input copies (in `_paired_time`) keep one side from corrupting the other's input.
    Returns ('frame', meta, arrays)."""
    snap = _snapshot_task(task)
    _perf = time.perf_counter                  # capture the clocks BEFORE the candidate is exec'd
    _wall = time.perf_counter
    fw = snap.framework
    meta: dict = {"framework": fw, "mode": "compare", "contract": "function"}
    arrays: dict = {}
    use_cuda = False
    _cuda_sync = _cuda_event = None            # CUDA callables, captured pre-exec (see _child_run_function)
    if fw == "torch":
        import torch
        dev = snap.device
        if dev == "auto":
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        os.environ["EVOLVER_DEVICE"] = dev
        use_cuda = dev == "cuda"
        _cuda_sync = torch.cuda.synchronize
        _cuda_event = torch.cuda.Event
        meta["device"] = dev

    try:
        base = _load_run(a.baseline)
        cand = _load_run(a.solution)
    except Exception as e:
        meta["load_error"] = f"load failed: {e}"
        return ("frame", meta, arrays)

    got = 0
    try:
        for k in range(snap.n_correctness):
            X = snap.gen_inputs(a.seed + 1000 + k)
            arrays[f"corr/{k}"] = _to_cpu_array(cand(_copy_input(X)))   # candidate's own input copy
            got = k + 1
    except Exception as e:
        meta["correctness_error"] = f"correctness raised: {e}"
    meta["n_correctness"] = got

    try:
        bd, cd, cand_outs, (b_bench, c_bench) = _paired_time(
            lambda x: base(x), lambda x: cand(x), snap.gen_inputs,
            snap.warmup, a.reps, a.seed, use_cuda, fw == "torch", _perf, _wall,
            _cuda_event, _cuda_sync)
        ntimed = 0
        for r, out in enumerate(cand_outs):
            arrays[f"timed/{r}"] = _to_cpu_array(out)
            ntimed = r + 1
        meta["baseline_durations_ms"] = bd
        meta["candidate_durations_ms"] = cd
        meta["baseline_bench_wall_ms"] = b_bench
        meta["candidate_bench_wall_ms"] = c_bench
        meta["bench_wall_ms"] = b_bench + c_bench
        meta["n_iters"] = len(cd)
        meta["n_timed"] = ntimed
    except Exception as e:
        meta["bench_error"] = f"compare timing raised: {e}"
    return ("frame", meta, arrays)


def _child_compare_module(task, a):
    """UNTRUSTED measure-child, module contract compare mode: paired baseline-vs-candidate timing +
    the candidate's RAW outputs (correctness set + every timed rep). Both modules use the reference
    weights; only candidate outputs are shipped (the baseline is the speed reference, not
    correctness-checked, as before). Returns ('frame', meta, arrays)."""
    import torch
    _perf = time.perf_counter                  # capture the clocks BEFORE the candidate is exec'd
    _wall = time.perf_counter
    _cuda_sync = torch.cuda.synchronize        # bound before exec; see _child_run_function
    _cuda_event = torch.cuda.Event
    meta: dict = {"framework": "torch", "mode": "compare", "contract": "module"}
    arrays: dict = {}
    try:
        Model, get_inputs, get_init, device, use_cuda, dev = _module_setup(task)
    except Exception as e:
        meta["load_error"] = f"problem load failed: {e}"
        return ("frame", meta, arrays)
    meta["device"] = dev

    def to_dev(xs):
        return [t.to(device) if torch.is_tensor(t) else t for t in xs]

    torch.manual_seed(0)
    ref_m = Model(*get_init()).to(device).eval()

    corr_inputs = []
    for k in range(task.n_correctness):
        torch.manual_seed(a.seed + 1000 + k)
        corr_inputs.append(to_dev(get_inputs()))

    try:
        base_m = _module_load_new(a.baseline, get_init, ref_m, device)
        cand_m = _module_load_new(a.solution, get_init, ref_m, device)
    except Exception as e:
        meta["load_error"] = f"solution load failed: {e}"
        return ("frame", meta, arrays)

    got = 0
    try:
        with torch.no_grad():
            for k, xs in enumerate(corr_inputs):
                arrays[f"corr/{k}"] = _to_cpu_array(cand_m(*xs))
                got = k + 1
    except Exception as e:
        meta["correctness_error"] = f"correctness raised: {e}"
    meta["n_correctness"] = got

    def gen(s):
        torch.manual_seed(s)
        return to_dev(get_inputs())

    try:
        bd, cd, cand_outs, (b_bench, c_bench) = _paired_time(
            lambda x: base_m(*x), lambda x: cand_m(*x), gen,
            task.warmup, a.reps, a.seed, use_cuda, True, _perf, _wall,
            _cuda_event, _cuda_sync)
        ntimed = 0
        for r, out in enumerate(cand_outs):
            arrays[f"timed/{r}"] = _to_cpu_array(out)
            ntimed = r + 1
        meta["baseline_durations_ms"] = bd
        meta["candidate_durations_ms"] = cd
        meta["baseline_bench_wall_ms"] = b_bench
        meta["candidate_bench_wall_ms"] = c_bench
        meta["bench_wall_ms"] = b_bench + c_bench
        meta["n_iters"] = len(cd)
        meta["n_timed"] = ntimed
    except Exception as e:
        meta["bench_error"] = f"compare timing raised: {e}"
    return ("frame", meta, arrays)


# ---- lm_generate contract: autoregressive token-match + per-step KL ---------------

def _lm_device(task):
    import torch
    dev = task.device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.environ["EVOLVER_DEVICE"] = dev
    return dev, dev == "cuda"


def _lm_problem(task):
    """exec the trusted lm problem_src → (load_model, make_prompts)."""
    pns: dict = {}
    exec(compile(task.problem_src, "<problem>", "exec"), pns)
    return pns["load_model"], pns["make_prompts"]


def _lm_logits(model, ids):
    out = model(ids)
    return out.logits if hasattr(out, "logits") else out


def _lm_greedy(model, prompt_ids, max_new_tokens):
    """Free greedy autoregressive decode → gen_ids [B, max_new_tokens]. Uses an
    incremental `step_logits(input_ids, past)->(logits[B,V], past)` (a real KV-cache)
    if the model provides one, else a full re-forward over the growing prefix."""
    import torch
    step = getattr(model, "step_logits", None)
    ids, past, gen = prompt_ids, None, []
    for _ in range(max_new_tokens):
        if callable(step):
            logits_last, past = step(ids if past is None else ids[:, -1:], past)
        else:
            logits_last = _lm_logits(model, ids)[:, -1, :]
        nxt = torch.argmax(logits_last, dim=-1, keepdim=True)
        gen.append(nxt)
        ids = torch.cat([ids, nxt], dim=1)
    return torch.cat(gen, dim=1)


def _lm_teacher_logp(model, full_ids, prompt_len, n_new, log_softmax):
    """Per-step log-probs (float64) of `model` predicting the n_new tokens after the
    prompt, teacher-forced on full_ids = cat(prompt, reference_continuation). [B,n_new,V]."""
    logits = _lm_logits(model, full_ids)
    return log_softmax(logits[:, prompt_len - 1: prompt_len - 1 + n_new, :].double(), dim=-1)


def _lm_load_modelnew(load_model, path, device):
    import torch
    ns: dict = {}
    with open(path, encoding="utf-8") as fh:
        exec(compile(fh.read(), "<sol>", "exec"), ns)
    torch.manual_seed(0)
    base = load_model().to(device).eval()        # own fresh base, so it can't corrupt the ref
    return ns["ModelNew"](base).to(device).eval()


def _lm_paired_tps(base_m, cand_m, prompts, max_new, n_tokens, reps, use_cuda, perf,
                   cuda_event=None, cuda_sync=None):
    """Paired in-process throughput (tokens/sec) of a full generation on the same prompt batch each
    rep. The order alternates (baseline-first on even reps, candidate-first on odd) so cache/thermal
    drift can't bias one side; bd[r]/cd[r] stay paired. Also returns the candidate's generated ids
    per rep (the decode's return value, captured after timing — free) so the supervisor can validate
    every timed rep. Returns (baseline_tps, candidate_tps, candidate_ids_per_rep).

    The clock and CUDA callables are bound by the caller before exec, as in `_paired_time`: tokens/sec
    is the acceptance metric here, so a forged elapsed time would win outright."""
    import torch

    def _ms_ids(model):
        if use_cuda:
            cuda_sync()                        # captured-before-exec CUDA callables (see _paired_time)
            s = cuda_event(enable_timing=True)
            e = cuda_event(enable_timing=True)
            s.record(); ids = _lm_greedy(model, prompts, max_new); e.record()
            cuda_sync()
            return s.elapsed_time(e), ids
        t0 = perf()
        ids = _lm_greedy(model, prompts, max_new)
        return (perf() - t0) * 1000.0, ids

    bd, cd, cand_ids_per_rep = [], [], [None] * reps
    with torch.no_grad():
        _lm_greedy(base_m, prompts, max_new); _lm_greedy(cand_m, prompts, max_new)  # warmup
        if use_cuda:
            cuda_sync()
        for r in range(reps):
            if r % 2 == 0:
                b_ms, _ = _ms_ids(base_m); c_ms, c_ids = _ms_ids(cand_m)
            else:
                c_ms, c_ids = _ms_ids(cand_m); b_ms, _ = _ms_ids(base_m)
            cand_ids_per_rep[r] = c_ids
            bd.append(n_tokens / (b_ms / 1000.0) if b_ms > 0 else 0.0)
            cd.append(n_tokens / (c_ms / 1000.0) if c_ms > 0 else 0.0)
    return bd, cd, cand_ids_per_rep


def _child_compare_lm(task, a):
    """UNTRUSTED measure-child, lm_generate compare mode. Runs the candidate's greedy decode (one
    quality decode + the paired timed decodes) and ships the candidate's generated token IDS (quality
    + every timed rep) plus ADVISORY mean_kl/max_kl + tokens/sec. Builds NO verdict — the supervisor
    recomputes the reference ids and decides token-match (the binding gate). Returns ('frame', meta,
    arrays).

    KL is computed here and shipped as advisory telemetry only: verifying it would require running
    candidate code in the trusted process, defeating the isolation."""
    import torch
    from torch.nn.functional import log_softmax as _ls
    _perf = time.perf_counter                  # capture the clock BEFORE the candidate is exec'd
    _cuda_sync = torch.cuda.synchronize        # bound before exec; see _child_run_function
    _cuda_event = torch.cuda.Event
    meta: dict = {"framework": "torch", "mode": "compare", "contract": "lm_generate"}
    arrays: dict = {}
    dev, use_cuda = _lm_device(task)
    device = torch.device(dev)
    meta["device"] = dev
    max_new, n_prompts = task.max_new_tokens, task.num_prompts
    try:
        load_model, make_prompts = _lm_problem(task)
    except Exception as e:
        meta["load_error"] = f"problem load failed: {e}"
        return ("frame", meta, arrays)
    torch.manual_seed(0)
    ref_model = load_model().to(device).eval()
    prompts = make_prompts(a.seed, n_prompts).to(device)
    prompt_len = int(prompts.shape[1])
    with torch.no_grad():
        ref_ids = _lm_greedy(ref_model, prompts, max_new)
        ref_full = torch.cat([prompts, ref_ids], dim=1)
        ref_logp = _lm_teacher_logp(ref_model, ref_full, prompt_len, max_new, _ls)
    try:
        cand_m = _lm_load_modelnew(load_model, a.solution, device)
        base_m = _lm_load_modelnew(load_model, a.baseline, device)
    except Exception as e:
        meta["load_error"] = f"solution load failed: {e}"
        return ("frame", meta, arrays)

    try:
        with torch.no_grad():
            cand_ids = _lm_greedy(cand_m, prompts, max_new)
            arrays["cand_ids"] = _to_cpu_array(cand_ids)
            if tuple(cand_ids.shape) == tuple(ref_ids.shape):     # advisory KL only when comparable
                cand_logp = _lm_teacher_logp(cand_m, ref_full, prompt_len, max_new, _ls)
                kl = (ref_logp.exp() * (ref_logp - cand_logp)).sum(dim=-1)   # [B, T] nats
                meta["mean_kl"] = float(kl.mean().item())
                meta["max_kl"] = float(kl.max().item())
    except Exception as e:
        meta["correctness_error"] = f"quality eval raised: {e}"

    try:
        bd, cd, ids_per_rep = _lm_paired_tps(base_m, cand_m, prompts, max_new,
                                             n_prompts * max_new, a.reps, use_cuda, _perf,
                                             _cuda_event, _cuda_sync)
        meta["baseline_tps"], meta["candidate_tps"], meta["n_iters"] = bd, cd, len(cd)
        nt = 0
        for r, ids in enumerate(ids_per_rep):
            if ids is not None:
                arrays[f"timed_ids/{r}"] = _to_cpu_array(ids)
                nt = r + 1
        meta["n_timed"] = nt
    except Exception as e:
        meta["bench_error"] = f"bench raised: {e}"
    return ("frame", meta, arrays)


def _child_run_lm(task, a):
    """UNTRUSTED measure-child, lm_generate single solution (e.g. the gen-0 baseline). Ships the
    candidate's generated token IDS (quality decode + every timed rep) + throughput. Builds NO
    verdict — the supervisor recomputes the reference ids and decides token-match. Returns
    ('frame', meta, arrays)."""
    import torch
    _perf = time.perf_counter                  # capture the clock BEFORE the candidate is exec'd
    _cuda_sync = torch.cuda.synchronize        # bound before exec; see _child_run_function
    _cuda_event = torch.cuda.Event
    meta: dict = {"framework": "torch", "mode": a.mode, "contract": "lm_generate"}
    arrays: dict = {}
    dev, use_cuda = _lm_device(task)
    device = torch.device(dev)
    meta["device"] = dev
    max_new, n_prompts = task.max_new_tokens, task.num_prompts
    try:
        load_model, make_prompts = _lm_problem(task)
    except Exception as e:
        meta["load_error"] = f"problem load failed: {e}"
        return ("frame", meta, arrays)
    prompts = make_prompts(a.seed, n_prompts).to(device)
    try:
        m = _lm_load_modelnew(load_model, a.solution, device)
    except Exception as e:
        meta["load_error"] = f"solution load failed: {e}"
        return ("frame", meta, arrays)

    if a.mode in ("both", "correctness"):
        try:
            with torch.no_grad():
                arrays["cand_ids"] = _to_cpu_array(_lm_greedy(m, prompts, max_new))
        except Exception as e:
            meta["correctness_error"] = f"quality eval raised: {e}"

    if a.mode in ("both", "bench"):
        n_tokens = n_prompts * max_new
        durations, tps = [], []
        nt = 0
        try:
            with torch.no_grad():
                _lm_greedy(m, prompts, max_new)            # warmup
                if use_cuda:
                    _cuda_sync()                           # captured-before-exec CUDA callables
                for r in range(a.reps):
                    if use_cuda:
                        _cuda_sync()
                        s = _cuda_event(enable_timing=True); e = _cuda_event(enable_timing=True)
                        s.record(); ids = _lm_greedy(m, prompts, max_new); e.record()
                        _cuda_sync(); ms = s.elapsed_time(e)
                    else:
                        t0 = _perf(); ids = _lm_greedy(m, prompts, max_new); ms = (_perf() - t0) * 1000.0
                    durations.append(ms)
                    tps.append(n_tokens / (ms / 1000.0) if ms > 0 else 0.0)
                    arrays[f"timed_ids/{r}"] = _to_cpu_array(ids)
                    nt = r + 1
        except Exception as e:
            meta["bench_error"] = f"bench raised: {e}"
        meta["durations_ms"] = durations
        meta["tokens_per_sec"] = tps
        meta["n_iters"] = len(durations)
        meta["n_timed"] = nt
    return ("frame", meta, arrays)


# ---- crunch_model contract: predictive-model tournaments (per-moon Spearman) -------

def _crunch_problem(task):
    pns: dict = {}
    exec(compile(task.problem_src, "<problem>", "exec"), pns)
    return pns["load_data"]


def _rankdata(a):
    """Ranks with AVERAGE ranks for ties (scipy 'average' method). Ordinal ranks would over-state
    Spearman when values tie (e.g. returning 1.0 where scipy gives 0.9487)."""
    import numpy as np
    a = np.asarray(a, dtype=float)
    n = len(a)
    order = a.argsort(kind="mergesort")     # stable, so equal values stay contiguous
    sa = a[order]
    ranks_sorted = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sa[j + 1] == sa[i]:
            j += 1
        ranks_sorted[i:j + 1] = (i + j) / 2.0   # mean of the 0-based ranks in this tie group
        i = j + 1
    ranks = np.empty(n, dtype=float)
    ranks[order] = ranks_sorted
    return ranks


def _spearman(pred, y):
    """Spearman rank correlation (numpy-only). 0.0 for degenerate/constant inputs."""
    import numpy as np
    pred = np.asarray(pred, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if pred.shape != y.shape or pred.size < 2:
        return 0.0
    if not np.all(np.isfinite(pred)) or np.std(pred) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    rp = _rankdata(pred); ry = _rankdata(y)
    rp = rp - rp.mean(); ry = ry - ry.mean()
    denom = math.sqrt(float((rp * rp).sum()) * float((ry * ry).sum()))
    return float((rp * ry).sum() / denom) if denom > 0 else 0.0


def _pearson(pred, y):
    """Pearson correlation (numpy-only). 0.0 for degenerate/constant inputs. This is the
    metric DataCrunch scores per moon."""
    import numpy as np
    pred = np.asarray(pred, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if pred.shape != y.shape or pred.size < 2:
        return 0.0
    if not np.all(np.isfinite(pred)) or np.std(pred) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    pred = pred - pred.mean(); y = y - y.mean()
    denom = math.sqrt(float((pred * pred).sum()) * float((y * y).sum()))
    return float((pred * y).sum() / denom) if denom > 0 else 0.0


def _crunch_score(task):
    return _pearson if getattr(task, "corr_method", "spearman") == "pearson" else _spearman


def _crunch_split(moons, train_frac):
    import numpy as np
    uniq = np.unique(moons)
    k = max(1, int(len(uniq) * train_frac))
    if k >= len(uniq):
        k = len(uniq) - 1                   # always hold out at least one moon
    return set(uniq[:k].tolist()), uniq[k:]


def _crunch_modelfns(path, label: str = "<sol>"):
    ns: dict = {}
    with open(path, encoding="utf-8") as fh:
        exec(compile(fh.read(), label, "exec"), ns)
    return ns["train"], ns["infer"]


def _wants_moons(fn) -> bool:
    """True iff `fn` opts into per-row era (moon) labels by declaring a parameter literally named
    `moons` (POSITIONAL_OR_KEYWORD or KEYWORD_ONLY). Name-based opt-in — not arity — so a frozen
    train(X, y) is untouched and a differently-named 3rd param (a hyperparameter like `alpha`) is
    never clobbered; the harness passes moons as a keyword. A callable with no inspectable
    signature (builtins/C) falls back to the 2-arg call."""
    import inspect
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    p = params.get("moons")
    return p is not None and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)


def _exc_desc(e: BaseException, kind: str, src_label: str = "<sol>") -> dict:
    """JSON-safe, ASCII-folded, bounded exception descriptor for side-attributed crunch errors:
    {"kind": "load"|"run"|"whitelist", "type": "ValueError", "msg": <=1500 chars,
     "where": "<sol>:42 in train" or ""}. `where` is the deepest traceback frame inside the
    labelled source (src_label), i.e. the line in the candidate/baseline file itself — exactly
    what a repair prompt needs. ASCII-fold at the source so the string can never crash a cp1252
    console downstream."""
    import traceback
    msg = str(e).encode("ascii", "replace").decode("ascii")[:1500]
    where = ""
    tb = getattr(e, "__traceback__", None)
    if tb is not None:
        for fr in reversed(traceback.extract_tb(tb)):
            if fr.filename == src_label:
                where = f"{src_label}:{fr.lineno} in {fr.name}"
                break
    return {"kind": kind, "type": e.__class__.__name__, "msg": msg, "where": where}


# ---- crunch_model import whitelist, ENFORCED at runtime in subprocess mode only -----------------
#
# crunch_whitelist.offlist_imports() was previously consulted ONLY at the human-operated `evolver
# crunch-export` CLI step (cli.py) -- never on the live measure/accept path. Docker mode (the
# default) needs no equivalent gate here: the image installs a small, FIXED package set at build
# time and runs with --network none, so a docker-mode candidate physically cannot import beyond
# that pre-baked set plus stdlib regardless of what this module says. EVOLVER_SANDBOX=subprocess
# has neither restriction (a candidate can import anything on the host's full Python environment),
# so THAT mode gets this static check as defense-in-depth. Scoped to crunch_model only: the
# whitelist is CrunchDAO-specific and every other contract has always imported freely.
#
# No bypass flag at this layer (unlike crunch-export's --allow-unlisted, a human-operated escape
# hatch for a legitimate case the export-time linter can't judge): a runtime gate silently
# bypassable by an env var isn't meaningfully a gate.
def _crunch_subprocess_mode() -> bool:
    """True only when EVOLVER_SANDBOX resolves to 'subprocess' (mirrors sandbox.py's own default:
    missing/anything-else means docker, so this stays off unless the env explicitly says otherwise)."""
    return os.environ.get("EVOLVER_SANDBOX", "docker").strip().lower() == "subprocess"


def _crunch_whitelist_reason(path: str | None, label: str) -> str | None:
    """Read `path`'s source and statically check its imports against the CrunchDAO whitelist.
    Returns a clear, whitelist-related failure reason (naming which side and which imports) or
    None when clean (including `path is None`, e.g. no baseline in single-solution mode -- not
    this check's concern; `_crunch_modelfns` is the one that must reject a genuinely missing
    solution path). `label` identifies which file failed ('solution' or 'baseline') since compare
    mode checks both sides. A read failure is reported here rather than deferred to the exec/compile
    that would otherwise raise it, so the reason is unambiguous even when both checks could fail."""
    if path is None:
        return None
    from evolver import crunch_whitelist
    try:
        with open(path, encoding="utf-8") as fh:
            src = fh.read()
    except OSError as e:
        return f"{label} unreadable for whitelist check: {e}"
    offlist = crunch_whitelist.offlist_imports(src)
    if not offlist:
        return None
    return (f"{label} imports not on the crunch_model whitelist: {', '.join(offlist)} "
            f"(EVOLVER_SANDBOX=subprocess has no install/network restriction, so this is enforced "
            f"at harness runtime; see crunch_whitelist.WHITELIST_ALIASES)")


def _crunch_predict(train_fn, infer_fn, X, y_train, moons, tr, val_moons_list):
    """Train on train-moon rows (which carry the REAL targets) then predict each held-out val moon's
    rows. Returns a list of 1-D float prediction arrays (one per val moon). The validation targets are
    NOT present in this scope (they were masked before the candidate ran), so the candidate cannot
    peek at them — and it never scores itself (the supervisor does).

    Era-aware opt-in: a candidate that declares a `moons` parameter (see _wants_moons) is given the
    per-row era labels — moons[tr] to train (era-aware fit: purged CV, per-era neutralization,
    era-bagging), and each val moon's own row-eras to infer (a constant-valued array, matching a
    real CrunchDAO per-iteration `moon` column). Passed as a keyword so a frozen train(X, y) /
    infer(model, X) candidate is called exactly as before. Era labels are not targets — no leakage."""
    import numpy as np
    tr_kw = {"moons": moons[tr]} if _wants_moons(train_fn) else {}
    model = train_fn(X[tr], y_train[tr], **tr_kw)
    inf_wants = _wants_moons(infer_fn)
    preds = []
    for m in val_moons_list:
        sel = moons == m
        inf_kw = {"moons": moons[sel]} if inf_wants else {}
        preds.append(np.asarray(infer_fn(model, X[sel], **inf_kw), dtype=float).ravel())
    return preds


def _crunch_keep(moons, screen_moons: int):
    """Row mask keeping only the first `screen_moons` unique moons (a cheap correctness pre-screen —
    fewer moons => faster train). 0 or >= the moon count keeps everything. Applied identically in
    the child setup (subsets the data) and the supervisor scorer (restricts the val-moon list), so
    the two agree on exactly which moons are scored — no spurious 'missing predictions'. Lives in
    trusted harness code, never the untrusted problem_src."""
    import numpy as np
    if not screen_moons or screen_moons <= 0:
        return np.ones(len(moons), dtype=bool)
    uniq = np.unique(moons)[:int(screen_moons)]
    return np.isin(moons, uniq)


def _crunch_child_setup(task, a):
    """Shared child setup: load the data, split moons, and MASK the validation targets in place so a
    candidate that stack-walks memory finds nothing useful. Returns (X, y_train, moons, tr,
    val_moons_list) or raises. With a.screen_moons>0 the data is first restricted to the first N
    moons (the cheap pre-screen)."""
    import numpy as np
    load_data = _crunch_problem(task)
    X, y, moons = load_data(a.seed)
    X = np.asarray(X, dtype=np.float32)
    moons = np.asarray(moons)
    y = np.array(y, dtype=float)                  # own copy so the in-place mask can't corrupt a cache
    keep = _crunch_keep(moons, getattr(a, "screen_moons", 0))
    if not keep.all():
        X, y, moons = X[keep], y[keep], moons[keep]
    train_moons, val_moons = _crunch_split(moons, task.train_frac)
    tr = np.isin(moons, list(train_moons))
    y[~tr] = 0.0                                   # WITHHOLD validation targets from the candidate
    return X, y, moons, tr, [int(m) for m in val_moons]


def _child_compare_crunch(task, a):
    """UNTRUSTED measure-child, crunch_model compare mode. Trains the baseline + candidate on the
    masked data and ships their per-val-moon PREDICTIONS (never the targets, never a score). The
    supervisor computes the per-moon correlations against the withheld targets. Returns
    ('frame', meta, arrays).

    Every failure is SIDE-ATTRIBUTED (meta["baseline_error"] vs meta["candidate_error"], via
    _exc_desc): a baseline/champion crash is a measurement-infrastructure fault the controller
    retries, while a candidate crash is the candidate's own reject — conflating them (the old
    single try/except) let a champion OOM reject thousands of innocent candidates. A baseline
    failure returns EARLY without running the candidate: the paired measurement is already
    doomed, so training the candidate would only burn memory/time."""
    import gc
    meta: dict = {"framework": "numpy", "mode": "compare", "contract": "crunch_model"}
    arrays: dict = {}
    try:
        X, y_train, moons, tr, val_moons_list = _crunch_child_setup(task, a)
    except Exception as e:
        meta["load_error"] = f"problem load failed: {e}"
        return ("frame", meta, arrays)
    meta["val_moons"] = val_moons_list
    meta["n_iters"] = len(val_moons_list)
    if _crunch_subprocess_mode():
        reason = _crunch_whitelist_reason(a.baseline, "baseline")
        if reason is not None:
            meta["baseline_error"] = {"kind": "whitelist", "type": "WhitelistViolation",
                                      "msg": reason, "where": ""}
            return ("frame", meta, arrays)
        reason = _crunch_whitelist_reason(a.solution, "solution")
        if reason is not None:
            meta["candidate_error"] = {"kind": "whitelist", "type": "WhitelistViolation",
                                       "msg": reason, "where": ""}
            return ("frame", meta, arrays)
    try:
        bt, bi = _crunch_modelfns(a.baseline, "<baseline>")
    except Exception as e:
        meta["baseline_error"] = _exc_desc(e, "load", "<baseline>")
        return ("frame", meta, arrays)
    try:
        ct, ci = _crunch_modelfns(a.solution)
    except Exception as e:
        meta["candidate_error"] = _exc_desc(e, "load")
        return ("frame", meta, arrays)
    try:
        for i, p in enumerate(_crunch_predict(bt, bi, X, y_train, moons, tr, val_moons_list)):
            arrays[f"base_pred/{i}"] = _to_cpu_array(p)
    except Exception as e:
        meta["baseline_error"] = _exc_desc(e, "run", "<baseline>")
        return ("frame", meta, arrays)   # measurement doomed; skip the candidate entirely
    del bt, bi; gc.collect()   # release the baseline before the candidate trains (memory-bound)
    try:
        for i, p in enumerate(_crunch_predict(ct, ci, X, y_train, moons, tr, val_moons_list)):
            arrays[f"cand_pred/{i}"] = _to_cpu_array(p)
    except Exception as e:
        meta["candidate_error"] = _exc_desc(e, "run")
    return ("frame", meta, arrays)


def _child_run_crunch(task, a):
    """UNTRUSTED measure-child, crunch_model single solution (the gen-0 baseline). Ships the
    candidate's per-val-moon predictions; the supervisor scores them. Returns ('frame', meta,
    arrays)."""
    meta: dict = {"framework": "numpy", "mode": a.mode, "contract": "crunch_model"}
    arrays: dict = {}
    try:
        X, y_train, moons, tr, val_moons_list = _crunch_child_setup(task, a)
    except Exception as e:
        meta["load_error"] = f"problem load failed: {e}"
        return ("frame", meta, arrays)
    meta["val_moons"] = val_moons_list
    meta["n_iters"] = len(val_moons_list)
    if _crunch_subprocess_mode():
        reason = _crunch_whitelist_reason(a.solution, "solution")
        if reason is not None:
            meta["load_error"] = reason
            return ("frame", meta, arrays)
    try:
        tr_fn, inf_fn = _crunch_modelfns(a.solution)
    except Exception as e:
        meta["candidate_error"] = _exc_desc(e, "load")
        return ("frame", meta, arrays)
    try:
        for i, p in enumerate(_crunch_predict(tr_fn, inf_fn, X, y_train, moons, tr, val_moons_list)):
            arrays[f"cand_pred/{i}"] = _to_cpu_array(p)
    except Exception as e:
        meta["candidate_error"] = _exc_desc(e, "run")
    return ("frame", meta, arrays)


def _emit(result: dict, res_path: str | None, nonce: str | None) -> None:
    """Publish the trusted verdict. stdout stays for debugging, but the authoritative channel is
    a nonce-stamped file the parent validates (candidate code never sees the nonce — see main)."""
    print(json.dumps(result))
    if not (res_path and nonce):
        return
    try:
        tmp = res_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"_nonce": nonce, **result}, fh)
        os.replace(tmp, res_path)  # atomic: parent never reads a partial file
    except Exception as e:  # pragma: no cover - emit failure is reported, not raised
        print(json.dumps({"ok": False, "error": f"result emit failed: {e}"}))


def _build_argparser() -> argparse.ArgumentParser:
    """Argument parser shared by the supervisor and the measure-child (same CLI surface)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--measure-child", action="store_true",
                    help=argparse.SUPPRESS)  # internal: run measurement in the untrusted child
    ap.add_argument("--solution", required=True)
    ap.add_argument("--baseline", default=None)  # for --mode compare (paired timing)
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--mode", default="both")  # both|correctness|bench|compare
    ap.add_argument("--screen-moons", dest="screen_moons", type=int, default=0)  # crunch pre-screen
    return ap


_CHILD_RUN = {"function": _child_run_function, "module": _child_run_module,
              "lm_generate": _child_run_lm, "crunch_model": _child_run_crunch}
_CHILD_COMPARE = {"function": _child_compare_function, "module": _child_compare_module,
                  "lm_generate": _child_compare_lm, "crunch_model": _child_compare_crunch}


def _dispatch_child(task, a):
    """Measure-child entry, and the only call tree in which candidate code is exec'd. Returns
    ("frame", meta, arrays): raw outputs and timings, never a verdict."""
    return (_CHILD_COMPARE if a.mode == "compare" else _CHILD_RUN)[task.contract](task, a)


# Stdout protocol between the untrusted measure-child and the trusted supervisor. The child prefixes
# its ONE result line with a per-run token the supervisor generated and passed via env (then scrubbed
# from the child env). Candidate code in the child does not know this token, so it cannot forge a line
# the supervisor will accept — even other stdout noise (prints, tracebacks) is ignored. This token only
# authenticates child->supervisor; the REAL result nonce never enters the child's process at all.
_CHILD_TOKEN_ENV = "EVOLVER_CHILD_TOKEN"


def _measure_main(a) -> int:
    """UNTRUSTED measure-child: run the candidate, write its raw outputs to a frame file, and emit one
    token-stamped stdout line pointing at it. The result nonce and path are not in this process, and
    the supervisor re-checks every output, so a forged line gains nothing."""
    # Scrub the child->supervisor token from the environment BEFORE any candidate code runs, then
    # carry it as a local used only here (the trusted emit point), after the candidate has returned.
    token = os.environ.pop(_CHILD_TOKEN_ENV, "") or ""
    # Defensively ensure no stray result-channel vars leaked into the child (they are not forwarded).
    os.environ.pop("EVOLVER_RESULT_FILE", None)
    os.environ.pop("EVOLVER_RESULT_NONCE", None)

    from evolver.tasks import get_task
    task = get_task(a.task)
    # Errors travel as a frame carrying load_error; the scorer turns that into ok:false.
    try:
        _, meta, arrays = _dispatch_child(task, a)
    except ModuleNotFoundError as e:
        meta = {"load_error": f"missing dependency: {e} (install with: uv sync --extra gpu)"}
        arrays = {}
    except Exception as e:
        meta, arrays = {"load_error": f"harness error: {e}"}, {}

    # Emit exactly ONE token-stamped line, LAST, so the supervisor finds it past candidate noise.
    sys.stdout.flush()
    print(_child_result_line(token, meta, arrays), flush=True)
    sys.stdout.flush()
    # Hard-exit so no candidate-registered atexit hook, finalizer or thread can run after our line.
    os._exit(0)


def _child_result_line(token: str, meta: dict, arrays: dict) -> str:
    """Write the frame to a temp file (/tmp is the writable tmpfs in docker) and return the
    token-stamped line pointing at it: path, sha256 and size. If the frame can't be written the line
    carries an error instead, which the supervisor reports as ok:false."""
    import tempfile

    from evolver.tasks._harness_proto import frame_encode
    try:
        blob = frame_encode(meta=meta, arrays=arrays)
        fd, path = tempfile.mkstemp(prefix="evh_", suffix=".bin")
        with os.fdopen(fd, "wb") as fh:
            fh.write(blob)
        ptr = {"kind": "frame", "path": path,
               "sha256": hashlib.sha256(blob).hexdigest(), "nbytes": len(blob)}
    except Exception as e:
        ptr = {"kind": "error", "error": f"frame emit failed: {e}"}
    return f"{token} {json.dumps(ptr)}"


def _parse_child_result(stdout: str, token: str) -> dict | None:
    """Return the child's result dict from its token-stamped stdout line, or None if absent/garbage.

    Scans for the LAST line beginning with `<token> ` and parses the remainder as JSON. Candidate
    noise (or a forged plain-JSON line, as in the forged-stdout attack) lacks the per-run token and
    is ignored, so it can never be mistaken for the harness's verdict."""
    if not token:
        return None
    prefix = token + " "
    found = None
    for line in stdout.splitlines():
        if line.startswith(prefix):
            try:
                obj = json.loads(line[len(prefix):])
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                found = obj          # keep the LAST valid token-stamped line
    return found


def _timing_exceeds_walltime(payload: dict, wall_s: float) -> str | None:
    """Return a reason if the reported compute time is physically implausible, else None.

    See the constants at the top of this file for the ceiling/floor rules. Three cases are easy to
    confuse:
      - no duration series at all (correctness-only run): nothing to bound, returns None
      - a series present but summing to <= 0: forged, rejected
      - a series present without its wall bracket: forged, rejected

    The one exemption from the last rule is lm_generate, whose child reports tokens/sec and no
    bracket. It is recognised by `tokens_per_sec`, which only `_score_lm` ever writes. That holds
    only while `payload` is the supervisor's own scored verdict: passing the child's raw `meta` here
    would let any candidate claim the exemption.

    On CUDA the durations are device time while the brackets are host wall time, so a launch-bound
    kernel can legitimately sit under the floor; lower EVOLVER_TIMING_FLOOR_MULT there."""
    # (series, the wall bracket it is floored against)
    series = (
        ("durations_ms", "bench_wall_ms"),
        ("baseline_durations_ms", "baseline_bench_wall_ms"),
        ("candidate_durations_ms", "candidate_bench_wall_ms"),
    )

    def _pos(key):
        v = payload.get(key)
        return float(v) if isinstance(v, (int, float)) and math.isfinite(v) and v > 0.0 else None

    lm_rate_frame = "tokens_per_sec" in payload

    measured = []         # [(label, side_sum, side_anchor_ms_or_None)] for series with >=1 real rep
    total_ms = 0.0
    for label, anchor_key in series:
        v = payload.get(label)
        if not isinstance(v, list):
            continue                          # key absent / not a list -> this side simply not present
        nums = [float(x) for x in v if isinstance(x, (int, float)) and math.isfinite(x)]
        if not nums:
            continue                          # present but EMPTY (no rep measured) -> nothing to bound
        side_sum = sum(nums)
        total_ms += side_sum
        measured.append((label, side_sum, _pos(anchor_key)))
    if not measured:
        return None

    bench_ms = _pos("bench_wall_ms")
    wall_ms = max(wall_s, 0.0) * 1000.0

    # CEILING (over-reporting) — on the aggregate, against the tightened bench bracket or wall_s.
    ceil_mult = _env_float("EVOLVER_TIMING_CEIL_MULT",
                           _TIMING_CEIL_BENCH_MULT if bench_ms is not None else _TIMING_CEIL_WALL_MULT)
    ceil_anchor_ms = bench_ms if bench_ms is not None else wall_ms
    limit_ms = ceil_anchor_ms * ceil_mult + 50.0   # +50 ms slack for clock skew / loop overhead
    if total_ms > limit_ms:
        return f"reported {total_ms:.1f} ms compute > {limit_ms:.1f} ms wall-budget (over-reporting)"

    # FLOOR (under-reporting) — per side, each series against its own bracket.
    if not _floor_check_enabled():
        return None
    floor_mult = _env_float("EVOLVER_TIMING_FLOOR_MULT", _TIMING_FLOOR_MULT)
    for label, side_sum, side_anchor in measured:
        if side_anchor is not None:
            floor_ms = side_anchor * floor_mult
            if floor_ms > 0.0 and side_sum < floor_ms:
                return (f"reported {label} {side_sum:.3f} ms compute < {floor_ms:.1f} ms floor of "
                        f"{side_anchor:.1f} ms bench-loop wall-clock (under-reporting)")
        elif label == "durations_ms" and lm_rate_frame:
            if bench_ms is not None and side_sum <= 0.0:
                return (f"reported {label} {side_sum:.3f} ms compute <= 0 with a positive "
                        f"{bench_ms:.1f} ms bench-loop wall-clock (under-reporting)")
        else:
            return (f"reported {label} ({side_sum:.3f} ms compute) carries no per-side wall bracket "
                    f"(under-reporting / forged frame)")
    return None


def _validate_timed(arrays, meta, snap, a, ref_fn, cmp_fn):
    """Every timed-rep output must match the reference for that rep's input. Returns (all_ok,
    worst_diff). A missing output fails closed: the candidate must produce a verified-correct output
    on EVERY timed rep, so it can't return fast garbage during the measured section."""
    n = int(meta.get("n_iters", 0))
    if n <= 0:
        return True, 0.0
    all_ok, worst = True, 0.0
    for r in range(n):
        arr = arrays.get(f"timed/{r}")
        if arr is None:
            return False, float("inf")
        ok, diff = cmp_fn(arr, ref_fn(snap.gen_inputs(a.seed + r)))
        worst = max(worst, diff)
        if not ok:
            all_ok = False
    return all_ok, worst


def _score_function(task, a, meta: dict, arrays: dict) -> dict:
    """TRUSTED supervisor scorer for the function contract. Regenerates inputs + references and
    compares the child's shipped candidate outputs to them — over the held-out correctness set AND
    every timed rep — then reconstructs the exact result keys the controller/stats read. The
    candidate never ran in this process, so it cannot alter the references or the comparison."""
    import numpy as np
    snap = _snapshot_task(task)
    fw = meta.get("framework", snap.framework)
    mode = a.mode
    result: dict = {"ok": True, "task": a.task, "mode": mode, "framework": fw, "contract": "function"}
    if "device" in meta:
        result["device"] = meta["device"]
    if meta.get("load_error"):
        return {"ok": False, "task": a.task, "mode": mode, "error": meta["load_error"]}

    if fw == "torch":
        import torch

        def _ref(X):
            return snap.reference(X).detach().float()

        def _cmp(arr, ref):
            cand = torch.as_tensor(np.asarray(arr)).float()
            if tuple(cand.shape) != tuple(ref.shape):
                return False, float("inf")
            diff = float((cand - ref).abs().max().item())
            ok = math.isfinite(diff) and bool(torch.allclose(cand, ref, atol=snap.atol, rtol=snap.rtol))
            return ok, diff
    else:
        def _ref(X):
            return np.asarray(snap.reference(X), dtype=float)

        def _cmp(arr, ref):
            cand = np.asarray(arr, dtype=float)
            if cand.shape != ref.shape:
                return False, float("inf")
            diff = float(np.max(np.abs(cand - ref)))
            ok = bool(np.isfinite(diff)) and bool(np.allclose(cand, ref, atol=snap.atol, rtol=snap.rtol))
            return ok, diff

    if mode in ("both", "correctness", "compare"):
        correct, max_err = True, 0.0
        if meta.get("correctness_error"):
            result["error"] = meta["correctness_error"]
            correct, max_err = False, float("inf")
        else:
            got = int(meta.get("n_correctness", 0))
            if got < snap.n_correctness:           # candidate didn't produce every required output
                correct, max_err = False, float("inf")
            for k in range(got):
                arr = arrays.get(f"corr/{k}")
                if arr is None:
                    correct, max_err = False, float("inf"); break
                ok, diff = _cmp(arr, _ref(snap.gen_inputs(a.seed + 1000 + k)))
                max_err = max(max_err, diff)
                if not ok:
                    correct = False
            if not math.isfinite(max_err):
                correct = False
        result["correct"] = correct
        result["max_abs_err"] = max_err if math.isfinite(max_err) else None

    if mode in ("both", "bench"):
        if meta.get("bench_error"):
            result["ok"] = False
            result["error"] = meta["bench_error"]
        result["durations_ms"] = meta.get("durations_ms", [])
        result["n_iters"] = int(meta.get("n_iters", 0))
    elif mode == "compare":
        if meta.get("bench_error"):
            result["ok"] = False
            result["error"] = meta["bench_error"]
        result["baseline_durations_ms"] = meta.get("baseline_durations_ms", [])
        result["candidate_durations_ms"] = meta.get("candidate_durations_ms", [])
        result["n_iters"] = int(meta.get("n_iters", 0))

    # Validate EVERY timed-rep output against its reference: wherever a speed claim
    # coexists with a correctness gate, a fast-but-wrong timed rep now flips correct -> False.
    if mode in ("both", "compare") and not meta.get("bench_error"):
        timed_ok, timed_err = _validate_timed(arrays, meta, snap, a, _ref, _cmp)
        if not timed_ok:
            result["correct"] = False
            if math.isfinite(timed_err):
                cur = result.get("max_abs_err")
                result["max_abs_err"] = timed_err if cur is None else max(cur, timed_err)
    return result


def _score_module(task, a, meta: dict, arrays: dict) -> dict:
    """TRUSTED supervisor scorer for the KernelBench module contract. Rebuilds the reference Model
    from the trusted problem_src, regenerates the same seeded inputs, computes reference outputs, and
    compares the child's shipped candidate outputs (correctness set + every timed rep). The candidate
    never ran in this process."""
    import numpy as np
    import torch
    result: dict = {"ok": True, "task": a.task, "mode": a.mode, "framework": "torch", "contract": "module"}
    if "device" in meta:
        result["device"] = meta["device"]
    if meta.get("load_error"):
        return {"ok": False, "task": a.task, "mode": a.mode, "error": meta["load_error"]}
    try:
        Model, get_inputs, get_init, device, use_cuda, dev = _module_setup(task)
        torch.manual_seed(0)
        ref_m = Model(*get_init()).to(device).eval()
    except Exception as e:
        return {"ok": False, "task": a.task, "mode": a.mode, "error": f"problem load failed: {e}"}

    def _ref_cpu(seed):
        torch.manual_seed(seed)
        xs = [t.to(device) if torch.is_tensor(t) else t for t in get_inputs()]
        with torch.no_grad():
            return ref_m(*xs).float().cpu()

    def _cmp(arr, ref_cpu):
        cand = torch.as_tensor(np.asarray(arr)).float()
        if tuple(cand.shape) != tuple(ref_cpu.shape):
            return False, float("inf")
        diff = float((cand - ref_cpu).abs().max().item())
        ok = math.isfinite(diff) and bool(torch.allclose(cand, ref_cpu, atol=task.atol, rtol=task.rtol))
        return ok, diff

    if a.mode in ("both", "correctness", "compare"):
        correct, max_err = True, 0.0
        if meta.get("correctness_error"):
            result["error"] = meta["correctness_error"]
            correct, max_err = False, float("inf")
        else:
            got = int(meta.get("n_correctness", 0))
            if got < task.n_correctness:
                correct, max_err = False, float("inf")
            for k in range(got):
                arr = arrays.get(f"corr/{k}")
                if arr is None:
                    correct, max_err = False, float("inf"); break
                ok, diff = _cmp(arr, _ref_cpu(a.seed + 1000 + k))
                max_err = max(max_err, diff)
                if not ok:
                    correct = False
            if not math.isfinite(max_err):
                correct = False
        result["correct"] = correct
        result["max_abs_err"] = max_err if math.isfinite(max_err) else None

    if a.mode in ("both", "bench"):
        if meta.get("bench_error"):
            result["ok"] = False
            result["error"] = meta["bench_error"]
        result["durations_ms"] = meta.get("durations_ms", [])
        result["n_iters"] = int(meta.get("n_iters", 0))
    elif a.mode == "compare":
        if meta.get("bench_error"):
            result["ok"] = False
            result["error"] = meta["bench_error"]
        result["baseline_durations_ms"] = meta.get("baseline_durations_ms", [])
        result["candidate_durations_ms"] = meta.get("candidate_durations_ms", [])
        result["n_iters"] = int(meta.get("n_iters", 0))

    if a.mode in ("both", "compare") and not meta.get("bench_error"):
        n = int(meta.get("n_iters", 0))
        all_ok, worst = True, 0.0
        for r in range(n):
            arr = arrays.get(f"timed/{r}")
            if arr is None:
                all_ok, worst = False, float("inf"); break
            ok, diff = _cmp(arr, _ref_cpu(a.seed + r))
            worst = max(worst, diff)
            if not ok:
                all_ok = False
        if not all_ok:
            result["correct"] = False
            if math.isfinite(worst):
                cur = result.get("max_abs_err")
                result["max_abs_err"] = worst if cur is None else max(cur, worst)
    return result


def _score_lm(task, a, meta: dict, arrays: dict) -> dict:
    """TRUSTED supervisor scorer for lm_generate. Rebuilds the reference model + prompts, recomputes
    the reference token ids, and decides TOKEN-MATCH (the binding quality signal) from the
    candidate's shipped ids — over the quality decode AND every timed rep, taking the WORST, so a
    fast-garbage timed decode can't slip past a single matching decode. The reported
    token_match feeds the controller's decide_quality gate. mean_kl/max_kl are passed through as
    child-reported ADVISORY telemetry only (not verifiable without running candidate code here)."""
    import numpy as np
    import torch
    result: dict = {"ok": True, "task": a.task, "mode": a.mode, "framework": "torch",
                    "contract": "lm_generate"}
    if "device" in meta:
        result["device"] = meta["device"]
    if meta.get("load_error"):
        return {"ok": False, "task": a.task, "mode": a.mode, "error": meta["load_error"]}

    try:
        load_model, make_prompts = _lm_problem(task)
        dev = meta.get("device") or _lm_device(task)[0]
        device = torch.device(dev)
        torch.manual_seed(0)
        ref_model = load_model().to(device).eval()
        prompts = make_prompts(a.seed, task.num_prompts).to(device)
        with torch.no_grad():
            ref_ids = _lm_greedy(ref_model, prompts, task.max_new_tokens).detach().cpu().numpy()
    except Exception as e:
        return {"ok": False, "task": a.task, "mode": a.mode, "error": f"reference build failed: {e}"}

    def _tm(ids_arr):
        if ids_arr is None:
            return None
        ids = np.asarray(ids_arr)
        if ids.shape != ref_ids.shape:
            return None
        return float((ids == ref_ids).mean())

    # token-match over the quality decode AND every timed rep; the binding value is the WORST.
    tms = []
    if a.mode in ("both", "correctness", "compare"):
        tms.append(_tm(arrays.get("cand_ids")))
    for r in range(int(meta.get("n_iters", 0))):
        if f"timed_ids/{r}" in arrays:
            tms.append(_tm(arrays.get(f"timed_ids/{r}")))
    if meta.get("correctness_error"):
        agg_tm = 0.0
        result["error"] = meta["correctness_error"]
    elif not tms:
        agg_tm = None                       # nothing to score (e.g. pure bench with no ids)
    elif any(t is None for t in tms):
        agg_tm = 0.0                        # any shape mismatch -> fail
    else:
        agg_tm = min(tms)

    if a.mode == "compare":
        result["token_match"] = agg_tm if agg_tm is not None else 0.0
        result["mean_kl"] = float(meta.get("mean_kl", 0.0))     # advisory passthrough
        result["max_kl"] = float(meta.get("max_kl", 0.0))       # advisory passthrough
        result["quality_ok"] = bool(agg_tm is not None and agg_tm >= task.min_token_match)
        result["correct"] = True            # structurally valid; the binding gate is decide_quality
        result["baseline_tps"] = meta.get("baseline_tps", [])
        result["candidate_tps"] = meta.get("candidate_tps", [])
        result["n_iters"] = int(meta.get("n_iters", 0))
        if meta.get("bench_error"):
            result["ok"] = False
            result["error"] = meta["bench_error"]
        return result

    if a.mode in ("both", "correctness"):
        result["correct"] = bool(agg_tm is not None and agg_tm >= task.min_token_match)
    if a.mode in ("both", "bench"):
        result["durations_ms"] = meta.get("durations_ms", [])
        result["tokens_per_sec"] = meta.get("tokens_per_sec", [])
        result["n_iters"] = int(meta.get("n_iters", 0))
        if meta.get("bench_error"):
            result["ok"] = False
            result["error"] = meta["bench_error"]
    return result


def _clean_ascii(s, limit: int) -> str:
    """Bound + ASCII-fold an UNTRUSTED string from the child before it reaches reasons/prompts."""
    return str(s).encode("ascii", "replace").decode("ascii")[:limit]


def _side_error(meta_val) -> dict:
    """Sanitize a child-supplied side-error descriptor: only the four known keys survive, each
    ASCII-bounded (the child is untrusted; never embed its raw strings into verdicts)."""
    d = meta_val if isinstance(meta_val, dict) else {}
    return {"kind": _clean_ascii(d.get("kind", ""), 20),
            "type": _clean_ascii(d.get("type", "Error"), 80),
            "msg": _clean_ascii(d.get("msg", ""), 1500),
            "where": _clean_ascii(d.get("where", ""), 200)}


def _side_error_text(side: str, d: dict) -> str:
    txt = f"{side} failed: {d['type']}: {d['msg']}"
    return f"{txt} at {d['where']}" if d["where"] else txt


def _crunch_pred_diag(arrays: dict, prefix: str, val_moons_list, moons) -> dict:
    """Per-side prediction diagnostics computed by the TRUSTED supervisor: which per-moon arrays
    are missing, which have the wrong length (vs the moon's actual row count), the non-finite
    fraction, and whether every shipped array is constant. The correlation guards silently map
    all of these to corr 0.0 — this makes the defect visible (and repairable) instead."""
    import numpy as np
    missing: list[int] = []
    len_mismatch: list[list[int]] = []
    nonfinite = 0
    total = 0
    present = 0
    constant_all = True
    for i, m in enumerate(val_moons_list):
        p = arrays.get(f"{prefix}/{i}")
        want = int((moons == m).sum())
        if p is None:
            missing.append(i)
            continue
        p = np.asarray(p, dtype=float).ravel()
        present += 1
        if p.size != want:
            len_mismatch.append([i, int(p.size), want])
        total += int(p.size)
        nonfinite += int((~np.isfinite(p)).sum())
        fin = p[np.isfinite(p)]
        if fin.size and float(fin.std()) >= 1e-12:
            constant_all = False
    return {"n_moons": len(val_moons_list), "missing": missing, "len_mismatch": len_mismatch,
            "nonfinite_frac": (nonfinite / total) if total else 0.0,
            "all_constant": bool(present > 0 and constant_all)}


def _pred_defect_reason(diag: dict) -> str | None:
    """Short ASCII summary of the worst prediction defect, or None when clean. Priority: missing
    arrays > wrong length > non-finite values > constant output (each earlier one usually causes
    the later ones)."""
    if diag["missing"]:
        return f'missing predictions for {len(diag["missing"])}/{diag["n_moons"]} moons'
    if diag["len_mismatch"]:
        i, got, want = diag["len_mismatch"][0]
        more = f" (+{len(diag['len_mismatch']) - 1} more moons)" if len(diag["len_mismatch"]) > 1 else ""
        return f"moon {i}: expected {want} rows, got {got}{more}"
    if diag["nonfinite_frac"] > 0.0:
        return f'non-finite values in predictions (frac {diag["nonfinite_frac"]:.2f})'
    if diag["all_constant"]:
        return f'constant output on all {diag["n_moons"]} val moons'
    return None


def _score_crunch(task, a, meta: dict, arrays: dict) -> dict:
    """TRUSTED supervisor scorer for crunch_model. Re-loads the data (with the REAL validation
    targets the child never had) and computes the per-moon correlation of the candidate's shipped
    predictions against those held-out targets, so a candidate cannot report its own score. The targets
    are masked in the child's memory only: the loader and data files are still readable there.

    Verdict keys `error_side`/`baseline_error`/`candidate_error`/`incorrect_reason`/`*_diag` are
    produced ONLY here (the controller keys infra/repair semantics off them — see run_once's
    tier gates); a future contract must not set them without inheriting those semantics."""
    import numpy as np
    err = {"ok": False, "task": a.task, "mode": a.mode}
    if meta.get("load_error"):
        return {**err, "error": meta["load_error"]}
    try:
        load_data = _crunch_problem(task)
        X, y, moons = load_data(a.seed)          # noqa: F841 - X unused; needed for the data signature
        y = np.asarray(y, dtype=float)
        moons = np.asarray(moons)
        score = _crunch_score(task)
    except Exception as e:
        return {**err, "error": f"reference build failed: {e}"}
    if meta.get("baseline_error"):
        # FORGERY GUARD: an honest baseline failure returns BEFORE storing any prediction (the
        # baseline loop builds the full list, then stores — a raise ships zero base_pred arrays).
        # So baseline_error set together with ANY base_pred present is a candidate that stack-
        # walked the child frame to misattribute its own reject as infra (evading the reject
        # accounting + burning the job's retry budget). Downgrade it to the candidate's fault.
        if any(str(k).startswith("base_pred/") for k in arrays):
            d = _side_error(meta.get("candidate_error")
                            or {"type": "ForgedBaselineError", "kind": "run",
                                "msg": "baseline_error set despite present baseline predictions",
                                "where": ""})
            return {**err, "correct": False, "error": _side_error_text("candidate", d),
                    "error_side": "candidate", "candidate_error": d}
        d = _side_error(meta["baseline_error"])
        return {**err, "error": _side_error_text("baseline", d),
                "error_side": "baseline", "baseline_error": d}
    if meta.get("candidate_error"):
        d = _side_error(meta["candidate_error"])
        return {**err, "correct": False, "error": _side_error_text("candidate", d),
                "error_side": "candidate", "candidate_error": d}
    # ALWAYS recompute the validation split from trusted inputs (deterministic from the data +
    # train_frac; the honest child derives the identical list). Trusting meta["val_moons"] would
    # let a forged frame point scoring at TRAIN moons whose targets the child saw. Apply the SAME
    # screen-moon restriction the child used so the supervisor scores exactly the moons the child
    # produced (else a screened valid candidate looks defective for "missing" the dropped moons).
    keep = _crunch_keep(moons, getattr(a, "screen_moons", 0))
    _train_moons, val_moons = _crunch_split(moons[keep], task.train_frac)
    val_moons_list = [int(m) for m in val_moons]

    def corr_vec(prefix):
        out = []
        for i, m in enumerate(val_moons_list):
            pred = arrays.get(f"{prefix}/{i}")
            sel = moons == m
            out.append(float(score(np.asarray(pred), y[sel])) if pred is not None else 0.0)
        return out

    result: dict = {"ok": True, "task": a.task, "mode": a.mode, "framework": "numpy",
                    "contract": "crunch_model"}
    # The candidate defect gate (non-finite/constant/wrong-length -> incorrect) runs when the
    # candidate is being JUDGED: a paired compare (candidate vs champion), or a pre-SCREEN
    # (screen_moons>0). It must NOT run for the plain single-solution SEED measurement
    # (screen_moons==0, compare-less): that is trusted, and a legitimately-constant seed must still
    # measure correct (corr 0.0) so `evolver init` never hard-fails on it.
    screening = getattr(a, "screen_moons", 0) and getattr(a, "screen_moons", 0) > 0
    if a.mode == "compare":
        cc = corr_vec("cand_pred")
        result["baseline_corr"] = corr_vec("base_pred")
        result["candidate_corr"] = cc
        # A degenerate BASELINE is recorded in baseline_diag but never fails the comparison (it
        # just makes gains easier, which is fair) — only the candidate side gates.
        result["baseline_diag"] = _crunch_pred_diag(arrays, "base_pred", val_moons_list, moons)
        _apply_candidate_defect_gate(result, arrays, val_moons_list, moons, cc)
    else:
        cc = corr_vec("cand_pred")
        result["corr"] = cc
        if screening:
            _apply_candidate_defect_gate(result, arrays, val_moons_list, moons, cc)
        else:
            result["correct"] = bool(len(cc) > 0 and all(math.isfinite(v) for v in cc))
    result["n_iters"] = len(cc)
    return result


def _apply_candidate_defect_gate(result, arrays, val_moons_list, moons, cc) -> None:
    """Set result['candidate_diag'] and result['correct'] (+ 'incorrect_reason' on a defect) from
    the candidate's shipped predictions. Shared by the paired compare and the pre-screen so both
    reject the same defective-prediction classes (non-finite / constant / wrong-length / missing)."""
    diag = _crunch_pred_diag(arrays, "cand_pred", val_moons_list, moons)
    result["candidate_diag"] = diag
    defect = _pred_defect_reason(diag)
    if defect is not None:
        result["correct"] = False
        result["incorrect_reason"] = f"candidate predictions defective: {defect}"
    else:
        result["correct"] = bool(len(cc) > 0 and all(math.isfinite(v) for v in cc))


def _score_from_frame(a, task, ptr: dict) -> dict:
    """Read + integrity-check the child's frame file, decode it safely (no code execution), and score
    it in the trusted supervisor. Any read/size/sha/decode anomaly fails closed."""
    from evolver.tasks._harness_proto import FrameError, frame_decode
    err = {"ok": False, "task": a.task, "mode": a.mode}
    path = ptr.get("path")
    if not isinstance(path, str):
        return {**err, "error": "frame pointer missing path"}
    try:
        with open(path, "rb") as fh:
            blob = fh.read()
    except OSError as e:
        return {**err, "error": f"frame unreadable: {e}"}
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    nbytes = ptr.get("nbytes")
    if isinstance(nbytes, int) and len(blob) != nbytes:
        return {**err, "error": "frame size mismatch"}
    sha = ptr.get("sha256")
    if isinstance(sha, str) and hashlib.sha256(blob).hexdigest() != sha:
        return {**err, "error": "frame sha mismatch"}
    try:
        meta, arrays = frame_decode(blob)
    except FrameError as e:
        return {**err, "error": f"frame rejected: {e}"}
    except Exception as e:   # pragma: no cover - defensive
        return {**err, "error": f"frame decode failed: {e}"}
    contract = getattr(task, "contract", "function")
    if contract == "module":
        scored = _score_module(task, a, meta, arrays)
    elif contract == "lm_generate":
        scored = _score_lm(task, a, meta, arrays)
    elif contract == "crunch_model":
        scored = _score_crunch(task, a, meta, arrays)
    else:
        scored = _score_function(task, a, meta, arrays)
    # Carry the child's wall brackets into the verdict for _timing_exceeds_walltime. Only positive
    # finite values: a missing or garbage bracket then reads as absent, which the floor rejects.
    if isinstance(scored, dict):
        for key in ("bench_wall_ms", "baseline_bench_wall_ms", "candidate_bench_wall_ms"):
            v = meta.get(key)
            if isinstance(v, (int, float)) and math.isfinite(v) and v > 0.0:
                scored[key] = float(v)
    return scored


def _supervisor_score(a, obj: dict) -> dict:
    """Turn the child's token-stamped object into the trusted verdict. Anything but a frame fails
    closed: there is no message a child can send that is taken as a verdict."""
    from evolver.tasks import get_task
    err = {"ok": False, "task": a.task, "mode": a.mode}
    try:
        task = get_task(a.task)
    except Exception as e:
        return {**err, "error": f"supervisor get_task failed: {e}"}
    if obj.get("kind") == "error":
        return {**err, "error": _clean_ascii(obj.get("error", "child error"), 400)}
    if obj.get("kind") != "frame":
        return {**err, "error": f"expected a frame, got {_clean_ascii(obj.get('kind'), 40)!r}"}
    return _score_from_frame(a, task, obj)


def _supervise(a, forwarded: list[str], res_path: str | None, nonce: str | None) -> None:
    """TRUSTED supervisor: spawn the measure-child without the result nonce/path in its environment,
    score the frame it reports, attach the nonce and write the authenticated file.

    It imports numpy/torch and the trusted task to compute references but never execs the candidate,
    so neither the nonce nor the references share an interpreter with candidate code. There is no
    inner timeout: a hung child is killed with the whole process tree by the sandbox, and the parent
    treats the missing file as a failure."""
    token = secrets.token_hex(16)
    child_env = dict(os.environ)
    # The result channel must NEVER reach the child: strip both even though we already popped them.
    child_env.pop("EVOLVER_RESULT_FILE", None)
    child_env.pop("EVOLVER_RESULT_NONCE", None)
    child_env[_CHILD_TOKEN_ENV] = token            # child->supervisor integrity token (not the nonce)
    cmd = [sys.executable, "-m", "evolver.tasks._harness", "--measure-child", *forwarded]
    wall0 = time.monotonic()
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=None,
                              env=child_env, text=True, encoding="utf-8", errors="replace")
    except Exception as e:  # spawn failure: emit an authenticated negative so the parent never blocks
        _emit({"ok": False, "error": f"measure-child spawn failed: {e}"}, res_path, nonce)
        return
    wall_s = time.monotonic() - wall0          # trusted wall-clock the child's timings must fit in
    obj = _parse_child_result(proc.stdout or "", token)
    if proc.returncode != 0 or obj is None:
        _emit({"ok": False, "task": a.task, "mode": a.mode,
               "error": f"measure-child produced no authenticated result (rc={proc.returncode})"},
              res_path, nonce)
        return
    payload = _supervisor_score(a, obj)        # recompute refs + build the verdict
    # Must be the scored verdict, never the child's raw meta; see _timing_exceeds_walltime.
    bad = _timing_exceeds_walltime(payload, wall_s)
    if bad is not None:                        # reported compute can't exceed physical wall-clock
        _emit({"ok": False, "task": a.task, "mode": a.mode,
               "error": f"timing sanity check failed ({bad})"}, res_path, nonce)
        return
    _emit(payload, res_path, nonce)


# Docker-mode nonce file; must match `sandbox._CONTAINER_NONCE_FILE`, which explains why the nonce is
# not passed via `-e`. A literal rather than an import, because this module runs standalone inside the
# container and only imports evolver lazily.
_DOCKER_NONCE_FILE = "/sandbox-out/.nonce"


def _read_docker_nonce() -> str | None:
    """Read-and-unlink the docker-mode nonce file, if present, as the supervisor's very first action
    (called before anything else in `main()` — including arg parsing — so the window in which the
    file exists on disk is as small as possible). Returns None in subprocess mode (no such file is
    ever written there; the nonce arrives via EVOLVER_RESULT_NONCE in the environment instead, as
    before). Unlink happens even if the read raises past the initial open, so a malformed file can't
    linger; a missing file (subprocess mode, or a race) is silently None, not an error."""
    try:
        with open(_DOCKER_NONCE_FILE, encoding="utf-8") as fh:
            nonce = fh.read().strip()
    except OSError:
        return None
    finally:
        try:
            os.unlink(_DOCKER_NONCE_FILE)
        except OSError:
            pass
    return nonce or None


def main() -> None:
    # In docker mode, read and unlink the nonce file before anything else, so it exists for as short a
    # time as possible. In subprocess mode there is no such file and the nonce arrives via the env.
    _docker_nonce = _read_docker_nonce()
    a = _build_argparser().parse_args()
    # Register env-conditional tasks (crunch_datacrunch, real-checkout KernelBench) in THIS process.
    # The harness runs as a fresh `python -m evolver.tasks._harness`, separate from the CLI/worker that
    # called register_env_tasks(); only the UNCONDITIONAL tasks self-register on import. EVOLVER_CRUNCH_DIR
    # is forwarded into the child env (docker -e / subprocess inherit), so the data dir resolves here —
    # without this, get_task("crunch_datacrunch") in the supervisor + measure-child raises KeyError.
    from evolver.tasks import register_env_tasks
    register_env_tasks()
    if a.measure_child:
        sys.exit(_measure_main(a))

    # Supervisor: capture+scrub the result channel here, where no candidate code will ever run.
    # The PATH still arrives via EVOLVER_RESULT_FILE in both modes (it is not a secret -- see
    # sandbox.py); the NONCE comes from the file read above in docker mode, else (subprocess mode,
    # where `_docker_nonce` is None) from the environment exactly as before.
    _res_path = os.environ.pop("EVOLVER_RESULT_FILE", None)
    _nonce = _docker_nonce if _docker_nonce is not None else os.environ.pop("EVOLVER_RESULT_NONCE", None)
    # Forward the original measurement args (everything except the internal flag) to the child.
    forwarded = ["--solution", a.solution, "--task", a.task,
                 "--seed", str(a.seed), "--reps", str(a.reps), "--mode", a.mode,
                 "--screen-moons", str(getattr(a, "screen_moons", 0))]
    if a.baseline is not None:
        forwarded += ["--baseline", a.baseline]
    _supervise(a, forwarded, _res_path, _nonce)


if __name__ == "__main__":
    main()
