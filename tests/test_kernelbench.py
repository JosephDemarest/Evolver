"""KernelBench tasks: bundled problems registered, correctness/speedup, module harness, loader."""
import os

import pytest

torch = pytest.importorskip("torch")
os.environ["EVOLVER_DEVICE"] = "cpu"

import evolver.tasks.kernelbench as kb  # noqa: E402
from evolver.sandbox import run_harness  # noqa: E402
from evolver.tasks import all_tasks, get_task  # noqa: E402


def _exec(src: str) -> dict:
    ns: dict = {}
    exec(compile(src, "<v>", "exec"), ns)
    return ns


def test_bundled_registered():
    t = all_tasks()
    assert "kb_l1_softmax" in t and "kb_l2_linear_gelu" in t
    assert get_task("kb_l1_softmax").contract == "module"
    assert get_task("kb_l1_softmax").problem_src.strip()


def test_softmax_correctness_and_speedup(best_of):
    Model = _exec(kb._SOFTMAX_PROBLEM)["Model"]
    get_inputs = _exec(kb._SOFTMAX_PROBLEM)["get_inputs"]
    torch.manual_seed(1)
    x = get_inputs()[0]
    ref = Model()(x)
    fast = _exec(kb._SOFTMAX_FAST)["ModelNew"]()
    seed = _exec(kb._SOFTMAX_SEED)["ModelNew"]()
    wrong = _exec(kb._SOFTMAX_WRONG)["ModelNew"]()
    assert torch.allclose(fast(x), ref, atol=1e-4)
    assert torch.allclose(seed(x), ref, atol=1e-4)
    assert not torch.allclose(wrong(x), ref, atol=1e-4)   # wrong dim

    assert best_of(fast, x) < best_of(seed, x)             # fused beats the per-row loop


def test_module_harness_end_to_end(tmp_path):
    # Run the REAL module harness subprocess on a FAST ModelNew and check the verdict shape.
    sol = tmp_path / "solution.py"
    sol.write_text(kb._GELU_FAST, encoding="utf-8")
    res = run_harness(str(sol), "kb_l2_linear_gelu", seed=5, reps=10, mode="both", timeout_s=120)
    assert res.get("ok") is True, res
    assert res.get("correct") is True
    assert res.get("contract") == "module"
    assert len(res.get("durations_ms", [])) == 10


def test_harness_rejects_wrong_modelnew(tmp_path):
    sol = tmp_path / "solution.py"
    sol.write_text(kb._GELU_WRONG, encoding="utf-8")          # ReLU instead of GELU
    res = run_harness(str(sol), "kb_l2_linear_gelu", seed=5, reps=6, mode="correctness", timeout_s=120)
    assert res.get("correct") is False


# A ModelNew that is CORRECT for the correctness set (first n_correctness forwards) but returns fast
# zeros for every call after (warmup + timed reps) for the module contract.
_GELU_REFS_THEN_ZEROS = '''\
import math
import torch
import torch.nn as nn


class ModelNew(nn.Module):
    def __init__(self, *args):
        super().__init__()
        self._calls = 0

    def forward(self, x, W, b):
        self._calls += 1
        t = x @ W + b
        out = 0.5 * t * (1.0 + torch.erf(t / math.sqrt(2.0)))
        return out if self._calls <= 4 else torch.zeros_like(out)   # n_correctness == 4
'''


def test_module_timed_reps_validated(tmp_path):
    """Finding 2 for the module contract: a ModelNew that passes the correctness set but returns
    zeros during the TIMED reps is caught -- the supervisor validates every timed-rep output against
    the reference Model, not just the correctness set."""
    sol = tmp_path / "solution.py"
    sol.write_text(_GELU_REFS_THEN_ZEROS, encoding="utf-8")
    res = run_harness(str(sol), "kb_l2_linear_gelu", seed=5, reps=10, mode="both", timeout_s=120)
    assert res.get("correct") is False, res


def test_loader_registers_real_format(tmp_path):
    d = tmp_path / "level1"
    d.mkdir(parents=True)
    (d / "1_demo.py").write_text(kb._SOFTMAX_PROBLEM, encoding="utf-8")
    assert kb.load_kernelbench_dir(str(tmp_path)) == 1
    t = get_task("kb_l1_1_demo")
    assert t.contract == "module" and t.stub_variants == []
    assert "ModelNew = Model" in t.seed_solution           # baseline seed
