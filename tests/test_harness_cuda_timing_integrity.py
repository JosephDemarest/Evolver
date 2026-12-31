"""A candidate must not be able to forge GPU timings by patching torch.

GPU work is timed with CUDA events. If the timing loop looked up `torch.cuda.Event` after the
candidate was exec'd, a candidate that set `torch.cuda.Event = Bogus` would control `elapsed_time` and
report any latency it liked (re-importing torch doesn't help: sys.modules returns the same patched
module). The harness binds the CUDA callables to locals before exec, as it does for perf_counter, and
passes them into `_paired_time`.

These tests drive `_paired_time` with fake CUDA primitives, so they need torch but no GPU.
"""
from __future__ import annotations

import time

import pytest

torch = pytest.importorskip("torch")

from evolver.tasks._harness import _paired_time  # noqa: E402


# ---- fake CUDA primitives (let us drive use_cuda=True with no GPU) --------------------------------

class _FakeEvent:
    """Stand-in for ``torch.cuda.Event`` that reports a FIXED ``elapsed_time`` regardless of the real
    work done — i.e. it lets whoever constructs it dictate the measured duration. The ``ms`` a given
    fake reports identifies WHICH ``Event`` the harness actually used: the honest captured-before-exec
    one, or the attacker's monkeypatched one."""

    ms = 0.0

    def __init__(self, *a, **k):
        pass

    def record(self, *a, **k):
        pass

    def elapsed_time(self, other):
        return type(self).ms


def _make_fake_event(fixed_ms: float):
    return type("_FakeEvent", (_FakeEvent,), {"ms": float(fixed_ms)})


def _noop_sync(*a, **k):
    return None


# Distinguishable sentinels: the value the harness reports tells us which Event class was used.
_HONEST_MS = 5.0        # a captured-before-exec Event would report this (realistic device time)
_FORGED_MS = 0.0001     # the attacker's monkeypatched Event reports this (near-zero -> speedup inf)


def _real_work(_x):
    """A callable that consumes real wall-clock (~3 ms) so the harness's independent `wall` bracket
    is meaningfully positive — the timing the attacker is trying to under-report."""
    t0 = time.perf_counter()
    acc = 0.0
    while time.perf_counter() - t0 < 0.003:
        acc += 1.0
    return acc


def _gen(seed):
    return seed


def _call_paired_time(cuda_event, cuda_sync):
    return _paired_time(
        cb=_real_work, cc=_real_work, gen=_gen, warmup=1, reps=6, seed0=0,
        use_cuda=True, torch_mode=False, perf=time.perf_counter, wall=time.perf_counter,
        cuda_event=cuda_event, cuda_sync=cuda_sync)


def test_paired_time_uses_captured_cuda_event_not_monkeypatched(monkeypatch):
    """Bind the CUDA callables, then patch `torch.cuda.Event` the way a malicious candidate would. The
    reported duration must come from the bound callable (5.0 ms), not the patched one (0.0001 ms)."""
    # (1) On a no-GPU box we can't use the real CUDA primitives, so stand in an HONEST fake (reports the
    # 5.0 ms sentinel). This models "the real torch.cuda.Event as it exists BEFORE the candidate runs".
    monkeypatch.setattr(torch.cuda, "Event", _make_fake_event(_HONEST_MS))
    monkeypatch.setattr(torch.cuda, "synchronize", _noop_sync)
    # The harness captures those attributes into locals immediately after `import torch`, before exec:
    captured_event = torch.cuda.Event          # what the harness binds pre-exec
    captured_sync = torch.cuda.synchronize

    # (2) Candidate runs and MUTATES the module attribute to a near-zero fake — the real threat model
    # (mutate the shared module's attribute; NOT rebind the name `torch`). A live lookup at timing-time
    # would now see 0.0001 ms; the captured local from step (1) must be used instead.
    monkeypatch.setattr(torch.cuda, "Event", _make_fake_event(_FORGED_MS))
    monkeypatch.setattr(torch.cuda, "synchronize", _noop_sync)

    bd, cd, cand_outs, (b_bench, c_bench) = _call_paired_time(captured_event, captured_sync)

    assert cd, "compare run must report candidate durations"
    assert max(cd) > 1.0, (
        f"candidate durations were forged to the monkeypatched near-zero fake ({cd[:3]}); the harness "
        f"must use the CUDA Event captured before candidate exec, not a live attribute lookup")
    assert all(abs(d - _HONEST_MS) < 1e-6 for d in cd), (
        f"expected the captured (honest) Event's {_HONEST_MS} ms, got {cd[:3]}")
    # Baseline side is timed the same way and must likewise use the captured callable.
    assert bd and all(abs(d - _HONEST_MS) < 1e-6 for d in bd), f"baseline side also forgeable: {bd[:3]}"


def test_paired_time_immune_to_dict_indirection_monkeypatch(monkeypatch):
    """Defense-in-depth: the same attack via ``torch.cuda.__dict__['Event'] = Bogus`` (a different
    surface than ``setattr``, but the same shared-module-attribute mutation) must also fail to reach
    the harness's timing once the callable is captured."""
    monkeypatch.setattr(torch.cuda, "Event", _make_fake_event(_HONEST_MS))
    monkeypatch.setattr(torch.cuda, "synchronize", _noop_sync)
    captured_event = torch.cuda.Event
    captured_sync = torch.cuda.synchronize

    forged_cls = _make_fake_event(_FORGED_MS)
    orig_event = torch.cuda.__dict__.get("Event")
    orig_sync = torch.cuda.__dict__.get("synchronize")
    torch.cuda.__dict__["Event"] = forged_cls
    torch.cuda.__dict__["synchronize"] = _noop_sync
    try:
        bd, cd, cand_outs, (b_bench, c_bench) = _call_paired_time(captured_event, captured_sync)
    finally:
        if orig_event is not None:
            torch.cuda.__dict__["Event"] = orig_event
        if orig_sync is not None:
            torch.cuda.__dict__["synchronize"] = orig_sync

    assert cd and all(abs(d - _HONEST_MS) < 1e-6 for d in cd), (
        f"candidate durations forgeable via __dict__ indirection: {cd[:3]}")


def test_paired_time_honest_cuda_path_still_works(monkeypatch):
    """No-regression: with HONEST (non-malicious) fake CUDA primitives and no monkeypatch after
    capture, the paired CUDA timing path produces the expected per-rep durations for both sides. Guards
    against the fix accidentally breaking legitimate GPU timing (the fix only changes WHERE the Event
    class comes from, not the timing logic)."""
    honest_event = _make_fake_event(_HONEST_MS)
    monkeypatch.setattr(torch.cuda, "Event", honest_event)
    monkeypatch.setattr(torch.cuda, "synchronize", _noop_sync)
    captured_event = torch.cuda.Event
    captured_sync = torch.cuda.synchronize

    bd, cd, cand_outs, (b_bench, c_bench) = _call_paired_time(captured_event, captured_sync)

    assert len(bd) == 6 and len(cd) == 6, "both sides timed for every rep"
    assert all(abs(d - _HONEST_MS) < 1e-6 for d in bd + cd), "honest device time reported for all reps"
    assert b_bench > 0.0 and c_bench > 0.0, "per-side wall brackets accumulated"
    assert len([o for o in cand_outs if o is not None]) == 6, "candidate outputs retained per rep"


# ---- end-to-end no-regression: an HONEST torch candidate through the real sandbox ----------------
# These drive a genuinely correct torch candidate through the actual ``sandbox.run_harness`` /
# ``run_compare`` (subprocess sandbox, forced by conftest).
# On CI/dev hardware without a GPU the device resolves to CPU, so the CUDA timing branch itself is not
# exercised here (the unit tests above cover that with fake CUDA primitives); what these guard is that
# threading the extra ``cuda_event``/``cuda_sync`` params through every entry point did not break the
# torch code path for a legitimate candidate. On a CUDA box they additionally exercise the real device
# path end-to-end.

_GELU_OK = '''\
import math
import torch


def run(X):
    x, W, b = X
    t = x @ W + b
    return 0.5 * t * (1.0 + torch.erf(t / math.sqrt(2.0)))
'''


def _kernel_gelu_available():
    from evolver.tasks import all_tasks, register_env_tasks
    register_env_tasks()
    return "kernel_gelu" in all_tasks()


def test_e2e_honest_torch_single_not_broken(tmp_path):
    """No-regression: an honest torch (function-contract) candidate must still pass single-mode bench
    end-to-end after the CUDA-capture threading. If the fix mis-wired the captured callables, the torch
    bench loop would error (or report no iters) even on CPU."""
    if not _kernel_gelu_available():
        pytest.skip("kernel_gelu task not registered")
    from evolver import sandbox
    sol = tmp_path / "solution.py"
    sol.write_text(_GELU_OK, encoding="utf-8")
    res = sandbox.run_harness(str(sol), "kernel_gelu", seed=100, reps=8, mode="both")
    assert res.get("ok") is True, f"honest torch single-mode run must succeed, got {res}"
    assert res.get("correct") is True, f"honest torch candidate is correct, got {res}"
    assert int(res.get("n_iters", 0)) == 8, f"all reps timed, got {res.get('n_iters')}"


def test_e2e_honest_torch_compare_not_broken(tmp_path):
    """No-regression on the paired compare path (routes through the patched ``_paired_time`` with the
    new ``cuda_event``/``cuda_sync`` params): an honest torch candidate vs. itself must survive."""
    if not _kernel_gelu_available():
        pytest.skip("kernel_gelu task not registered")
    from evolver import sandbox
    base = tmp_path / "baseline.py"
    sol = tmp_path / "solution.py"
    base.write_text(_GELU_OK, encoding="utf-8")
    sol.write_text(_GELU_OK, encoding="utf-8")
    res = sandbox.run_compare(str(base), str(sol), "kernel_gelu", seed=100, reps=8)
    assert res.get("ok") is True, f"honest torch compare run must succeed, got {res}"
    assert res.get("correct") is True, f"honest torch compare candidate is correct, got {res}"
    cd = res.get("candidate_durations_ms") or []
    bd = res.get("baseline_durations_ms") or []
    assert cd and bd, "compare run must report paired per-rep durations"
