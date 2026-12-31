"""Example optimized ModelNew for `kb_l2_linear_gelu` — what a real backend might produce.

Uses torch.compile to fuse `x @ W + b` and the GELU. On GPU this fuses into fewer kernels
(a real speedup); on CPU it needs a C compiler (inductor) and gracefully falls back to eager.

Use it as:
  - a few-shot example inside a builder prompt, or
  - a manual candidate: copy into runs/<id>/solution.py and re-bench.

A custom Triton/CUDA kernel via `torch.utils.cpp_extension.load_inline` is the next step up
(GPU only) — the swarm's job is to discover these; this file shows the shape of the answer.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self._fn = None

    @staticmethod
    def _eager(x, W, b):
        return F.gelu(x @ W + b)

    def _compiled(self):
        try:
            return torch.compile(self._eager, mode="max-autotune")
        except Exception:
            return self._eager   # inductor unavailable (e.g. no C compiler) -> eager

    def forward(self, x, W, b):
        if self._fn is None:                 # compile once, on first call (after warmup)
            self._fn = self._compiled()
        return self._fn(x, W, b)
