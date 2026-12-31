"""Demo task: row-standardize a matrix, optimize latency without changing the result.

Real, CPU-only, measurable on any machine (no GPU needed). The gen-0 seed is a slow
pure-Python triple loop; the offline `stub` backend's canned variants demonstrate
the three outcomes the verifier must distinguish:
  variant 0 (FAST)    -> correct + large speedup        => ACCEPTED
  variant 1 (SLOWER)  -> correct but slower than parent => REJECTED (tie/slower)
  variant 2 (WRONG)   -> faster but incorrect           => REJECTED (incorrect)
"""
from __future__ import annotations

import numpy as np

from .base import Task, register

N, D = 128, 256


def gen_inputs(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((N, D))


def reference(X) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    return (X - mu) / (sd + 1e-8)


SEED_SOLUTION = '''\
# gen-0 seed: deliberately slow pure-Python row standardization.
import math


def run(X):
    n = len(X)
    d = len(X[0]) if n else 0
    out = [[0.0] * d for _ in range(n)]
    for i in range(n):
        row = X[i]
        m = sum(float(v) for v in row) / d
        var = sum((float(v) - m) ** 2 for v in row) / d
        sd = math.sqrt(var) + 1e-8
        for j in range(d):
            out[i][j] = (float(row[j]) - m) / sd
    return out
'''

VARIANT_FAST = '''\
# numpy-vectorized: correct AND much faster than the pure-Python seed.
import numpy as np


def run(X):
    X = np.asarray(X, dtype=float)
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    return (X - mu) / (sd + 1e-8)
'''

VARIANT_SLOWER = '''\
# correct, but pointlessly round-trips through Python lists => slower than VARIANT_FAST.
import numpy as np


def run(X):
    X = np.asarray(X, dtype=float)
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    Y = (X - mu) / (sd + 1e-8)
    return [list(map(float, r)) for r in Y.tolist()]
'''

VARIANT_WRONG = '''\
# FASTER but INCORRECT: divides by variance, not std. Correctness gate must catch it.
import numpy as np


def run(X):
    X = np.asarray(X, dtype=float)
    mu = X.mean(axis=1, keepdims=True)
    var = X.var(axis=1, keepdims=True)
    return (X - mu) / (var + 1e-8)
'''

register(Task(
    task_id="example_vecops",
    description="Row-standardize a 128x256 matrix; minimize latency_ms with identical output.",
    gen_inputs=gen_inputs,
    reference=reference,
    atol=1e-6, rtol=1e-6,
    n_correctness=6, reps_default=40,
    seed_solution=SEED_SOLUTION,
    stub_variants=[VARIANT_FAST, VARIANT_SLOWER, VARIANT_WRONG],
    stub_hypotheses=["Vectorize the per-row loop with numpy.",
                     "Vectorize, then return Python lists.",
                     "Skip the square root: divide by variance."],
))
