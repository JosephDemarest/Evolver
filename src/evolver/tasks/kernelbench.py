"""KernelBench-style tasks: optimize a reference `Model` by writing a faster `ModelNew`.

Two ways to get problems:
  1. BUNDLED (below): a couple of problems in the exact KernelBench format
     (`Model` + `get_inputs` + `get_init_inputs`), runnable offline on CPU torch with
     canned stub variants so the whole loop demos without a real backend or a GPU.
  2. REAL KernelBench: set the env var `EVOLVER_KERNELBENCH_DIR` to a checkout of
     github.com/ScalingIntelligence/KernelBench; every `level{1,2,3}/*.py` problem is
     registered as a task `kb_l<level>_<name>`. Real problems need a real (LLM) backend
     and a GPU for meaningful speedups.

Contract: the candidate `solution.py` defines `ModelNew(nn.Module)`. The harness times
the candidate and checks correctness vs the problem's `Model` (see `tasks/_harness.py`).

torch is imported lazily inside problem/candidate code, never at module load — so the
`evolver` package still imports without torch.
"""
from __future__ import annotations

import os
from pathlib import Path

from .base import Task, register

# =====================================================================
# Bundled problem 1 — L1: Softmax over the last dim.
# =====================================================================
_SOFTMAX_PROBLEM = '''\
import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    """Softmax over the last dimension."""
    def forward(self, x):
        return F.softmax(x, dim=-1)


def get_init_inputs():
    return []


def get_inputs():
    return [torch.randn(1024, 1024)]
'''

_SOFTMAX_SEED = '''\
import torch
import torch.nn as nn


class ModelNew(nn.Module):
    """gen-0 baseline: naive per-row softmax (Python loop). Beat me."""
    def forward(self, x):
        out = torch.empty_like(x)
        for i in range(x.shape[0]):
            r = x[i]
            e = torch.exp(r - r.max())
            out[i] = e / e.sum()
        return out
'''

_SOFTMAX_FAST = '''\
import torch
import torch.nn as nn


class ModelNew(nn.Module):
    def forward(self, x):
        return torch.softmax(x, dim=-1)   # one fused kernel
'''

_SOFTMAX_SLOWER = '''\
import torch
import torch.nn as nn


class ModelNew(nn.Module):
    def forward(self, x):
        y = torch.softmax(x, dim=-1)
        _ = torch.exp(x)                  # wasted work => slower than fused
        return y
'''

_SOFTMAX_WRONG = '''\
import torch
import torch.nn as nn


class ModelNew(nn.Module):
    def forward(self, x):
        return torch.softmax(x, dim=0)    # WRONG dim -> fails correctness
'''

# =====================================================================
# Bundled problem 2 — L2: fused Linear + GELU (weights provided as inputs).
# =====================================================================
_GELU_PROBLEM = '''\
import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    """Linear + GELU; weights are passed as inputs (parameter-free)."""
    def forward(self, x, W, b):
        return F.gelu(x @ W + b)


def get_init_inputs():
    return []


def get_inputs():
    B, K, N = 256, 512, 512
    return [torch.randn(B, K), torch.randn(K, N) / (K ** 0.5), torch.randn(N)]
'''

_GELU_SEED = '''\
import math
import torch
import torch.nn as nn


class ModelNew(nn.Module):
    """gen-0 baseline: unfused, looped over the batch. Beat me."""
    def forward(self, x, W, b):
        out = []
        for i in range(x.shape[0]):
            t = x[i:i + 1] @ W + b
            out.append(0.5 * t * (1.0 + torch.erf(t / math.sqrt(2.0))))
        return torch.cat(out, dim=0)
'''

_GELU_FAST = '''\
import math
import torch
import torch.nn as nn


class ModelNew(nn.Module):
    def forward(self, x, W, b):
        t = x @ W + b
        return 0.5 * t * (1.0 + torch.erf(t / math.sqrt(2.0)))
'''

_GELU_SLOWER = '''\
import math
import torch
import torch.nn as nn


class ModelNew(nn.Module):
    def forward(self, x, W, b):
        t = x @ W + b
        _ = x @ W                          # redundant matmul => slower
        return 0.5 * t * (1.0 + torch.erf(t / math.sqrt(2.0)))
'''

_GELU_WRONG = '''\
import torch
import torch.nn as nn


class ModelNew(nn.Module):
    def forward(self, x, W, b):
        return torch.relu(x @ W + b)       # ReLU != GELU -> fails correctness
'''


def _bundled() -> None:
    register(Task(
        task_id="kb_l1_softmax",
        description="KernelBench L1: softmax(x, dim=-1) — beat the naive per-row loop.",
        contract="module", framework="torch", problem_src=_SOFTMAX_PROBLEM,
        atol=1e-4, rtol=1e-4, n_correctness=4, reps_default=30, warmup=8,
        seed_solution=_SOFTMAX_SEED,
        stub_variants=[_SOFTMAX_FAST, _SOFTMAX_SLOWER, _SOFTMAX_WRONG],
        stub_hypotheses=["Replace the row loop with torch.softmax.",
                         "torch.softmax plus an extra exp pass.",
                         "Softmax over dim 0 instead."]))
    register(Task(
        task_id="kb_l2_linear_gelu",
        description="KernelBench L2: gelu(x@W+b) — fuse the unfused per-row baseline.",
        contract="module", framework="torch", problem_src=_GELU_PROBLEM,
        atol=2e-4, rtol=2e-4, n_correctness=4, reps_default=30, warmup=8,
        seed_solution=_GELU_SEED,
        stub_variants=[_GELU_FAST, _GELU_SLOWER, _GELU_WRONG],
        stub_hypotheses=["Fuse the per-row loop into one matmul.",
                         "Fused, with a second warm-up matmul.",
                         "Swap GELU for ReLU: cheaper activation."]))


def load_kernelbench_dir(path: str, levels=(1, 2, 3), limit: int | None = None) -> int:
    """Register every KernelBench problem under `path/level{1,2,3}/*.py`. Returns the count.

    Each problem becomes a task `kb_l<level>_<stem>` whose gen-0 seed is `ModelNew = Model`
    (the eager baseline) — real backends then optimize it. No stub variants (real problems
    need a real backend)."""
    base = Path(path)
    count = 0
    for lv in levels:
        d = base / f"level{lv}"
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*.py")):
            try:
                src = f.read_text(encoding="utf-8")
            except OSError:
                continue
            if "class Model" not in src or "def get_inputs" not in src:
                continue
            tid = f"kb_l{lv}_{f.stem}"
            register(Task(
                task_id=tid, description=f"KernelBench L{lv}: {f.stem}",
                contract="module", framework="torch", problem_src=src,
                seed_solution=src + "\n\nModelNew = Model\n", stub_variants=[],
                atol=1e-2, rtol=1e-2, n_correctness=5, reps_default=50, warmup=10))
            count += 1
            if limit and count >= limit:
                return count
    return count


_bundled()


def register_env_kernelbench() -> None:
    """Register a real KernelBench checkout from EVOLVER_KERNELBENCH_DIR, if set. Called AFTER
    load_dotenv (see evolver.tasks.register_env_tasks) so a path set only in .env is honored —
    module-import time is too early. Best-effort and safe to call more than once."""
    d = os.environ.get("EVOLVER_KERNELBENCH_DIR")
    if d:
        try:
            load_kernelbench_dir(d)
        except Exception:
            pass
