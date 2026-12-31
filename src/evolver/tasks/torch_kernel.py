"""GPU kernel-speedup task (KernelBench-style): fused Linear + GELU.

Objective: compute `gelu(x @ W + b)` as fast as possible without changing the
result. The gen-0 seed is a deliberately slow, unfused implementation that loops
over the batch in Python (one tiny matmul + kernel launch per row); real speedups
come from fusing into a single matmul (and, for real runs, `torch.compile`,
custom Triton/CUDA kernels, better dtypes, etc.).

Runs on CUDA when available, else CPU (PyTorch) — the same fused-vs-unfused
speedup is measurable either way, so it's verifiable on any machine. Requires
PyTorch:  uv sync --extra gpu

IMPORTANT: torch is imported *inside* the callables, never at module load, so the
`evolver` package still imports (and the CPU MVP still runs) without torch.
"""
from __future__ import annotations

import os
from typing import Any

from .base import Task, register

B, K, N = 128, 256, 192  # batch, in-features, out-features (small => CPU-friendly demo)


def _device():
    import torch
    d = os.environ.get("EVOLVER_DEVICE", "auto")
    if d == "auto":
        d = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(d)


def gen_inputs(seed: int) -> Any:
    """Deterministic (x, W, b) on the resolved device. Held-out seeds at verify time."""
    import torch
    dev = _device()
    g = torch.Generator(device=dev.type).manual_seed(int(seed))
    x = torch.randn(B, K, generator=g, device=dev)
    W = torch.randn(K, N, generator=g, device=dev) / (K ** 0.5)
    b = torch.randn(N, generator=g, device=dev)
    return (x, W, b)


def reference(X: Any) -> Any:
    """Trusted oracle: PyTorch's own fused linear + exact GELU. Never seen by candidates."""
    import torch.nn.functional as F
    x, W, b = X
    return F.gelu(x @ W + b)


# ---- candidate programs (strings the builder/stub writes to solution.py) ----

SEED_SOLUTION = '''\
# gen-0 seed: correct but SLOW — loops over the batch in Python (one matmul +
# kernel launch per row). The thing to beat.
import math
import torch


def _gelu(t):
    return 0.5 * t * (1.0 + torch.erf(t / math.sqrt(2.0)))


def run(X):
    x, W, b = X
    rows = [_gelu(x[i:i + 1] @ W + b) for i in range(x.shape[0])]
    return torch.cat(rows, dim=0)
'''

VARIANT_FAST = '''\
# Fused: one matmul for the whole batch + vectorized GELU. Correct and much faster.
import math
import torch


def run(X):
    x, W, b = X
    t = x @ W + b
    return 0.5 * t * (1.0 + torch.erf(t / math.sqrt(2.0)))
'''

VARIANT_SLOWER = '''\
# Correct but does a redundant extra matmul => reliably slower than VARIANT_FAST
# on both CPU and GPU. Must be rejected as a tie/slower.
import math
import torch


def run(X):
    x, W, b = X
    t = x @ W + b
    _ = x @ W            # wasted recompute
    return 0.5 * t * (1.0 + torch.erf(t / math.sqrt(2.0)))
'''

VARIANT_WRONG = '''\
# FAST but INCORRECT: ReLU instead of GELU. Correctness gate must catch it.
import torch


def run(X):
    x, W, b = X
    return torch.relu(x @ W + b)
'''

register(Task(
    task_id="kernel_gelu",
    description="Fused Linear+GELU: minimize latency_ms of gelu(x@W+b) (CUDA if available, else CPU).",
    gen_inputs=gen_inputs,
    reference=reference,
    atol=2e-4, rtol=2e-4,           # fp32 matmul + erf-GELU vs F.gelu
    n_correctness=4, reps_default=30, warmup=8,
    framework="torch", device="auto",
    seed_solution=SEED_SOLUTION,
    stub_variants=[VARIANT_FAST, VARIANT_SLOWER, VARIANT_WRONG],
    stub_hypotheses=["Fuse the per-row loop into one matmul.",
                     "Fused, with a second warm-up matmul.",
                     "Swap GELU for ReLU: cheaper activation."],
))
