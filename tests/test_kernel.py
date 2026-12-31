"""GPU kernel task: correctness gate + that the fused variant really beats the seed.

Skips entirely when PyTorch isn't installed (the task is opt-in: `uv sync --extra gpu`).
Forces CPU so it runs in CI / on any machine.
"""
import os

import pytest

torch = pytest.importorskip("torch")
os.environ["EVOLVER_DEVICE"] = "cpu"

import evolver.tasks.torch_kernel as tk  # noqa: E402
from evolver.tasks import get_task        # noqa: E402


def _run_from(src: str):
    ns: dict = {}
    exec(compile(src, "<variant>", "exec"), ns)
    return ns["run"]


def test_correctness_gate():
    t = get_task("kernel_gelu")
    X = t.gen_inputs(7)
    ref = t.reference(X).float()
    fast = _run_from(tk.VARIANT_FAST)
    seed = _run_from(t.seed_solution)
    wrong = _run_from(tk.VARIANT_WRONG)
    assert torch.allclose(fast(X).float(), ref, atol=t.atol, rtol=t.rtol)
    assert torch.allclose(seed(X).float(), ref, atol=t.atol, rtol=t.rtol)
    assert not torch.allclose(wrong(X).float(), ref, atol=t.atol, rtol=t.rtol)  # ReLU != GELU


def test_fused_beats_seed(best_of):
    t = get_task("kernel_gelu")
    X = t.gen_inputs(1)
    # one fused matmul beats the per-row Python loop
    assert best_of(_run_from(tk.VARIANT_FAST), X) < best_of(_run_from(t.seed_solution), X)
