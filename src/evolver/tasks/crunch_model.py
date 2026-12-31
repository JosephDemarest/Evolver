"""Predictive-model tournaments (CrunchDAO DataCrunch-style): evolve a model that
ranks stocks per period, scored on OUT-OF-SAMPLE Spearman correlation.

The candidate defines `train(X, y)` and `infer(model, X)`; the harness trains on
train-period rows and scores per-period (per-"moon") Spearman on HELD-OUT periods.
The harness withholds the validation targets from `train` and `infer`, and tier-2 re-scores on a
second draw, which is what rejects a model that only fits the validation set by luck.

Bundled offline demo (`crunch_synth`): deterministic synthetic features with a real
signal, no network. The `stub` cycles three canned models that prove the gate:
  * GOOD    — a linear fit that recovers the signal  -> generalizes      -> ACCEPTED
  * OVERFIT — memorizes training NOISE (1-NN)         -> ~0 held-out corr -> REJECTED
  * WORSE   — constant prediction                     -> ~0 corr          -> REJECTED
"""
from __future__ import annotations

import os as _os

from .base import Task, register

# --- the trusted problem: deterministic synthetic panel (features -> per-moon target) ---
_PROBLEM = '''
import numpy as np

N_MOONS, N_STOCKS, D = 48, 50, 12

def load_data(seed):
    """Return (X [N,D], y [N], moons [N]). Features 0,1,2 carry a CONSISTENT signal across
    every moon (so a real model generalizes); features 3..11 are pure noise."""
    rng = np.random.default_rng(int(seed))
    w = np.zeros(D); w[0] = 1.0; w[1] = 0.7; w[2] = -0.5
    Xs, ys, ms = [], [], []
    for m in range(N_MOONS):
        X = rng.standard_normal((N_STOCKS, D))
        y = X @ w + rng.standard_normal(N_STOCKS) * 0.9        # signal + idiosyncratic noise
        Xs.append(X); ys.append(y); ms.append(np.full(N_STOCKS, m))
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(ms)
'''

# --- gen-0 seed: a deliberately weak baseline (predict a pure-noise feature) ---
_SEED = '''
import numpy as np

def train(X, y):
    return None

def infer(model, X):
    return X[:, -1]            # a noise feature -> ~0 rank correlation (weak baseline)
'''

# --- GOOD: linear least-squares recovers the signal -> generalizes out-of-sample ---
_GOOD = '''
import numpy as np

def train(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta

def infer(model, X):
    return X @ model
'''

# --- OVERFIT: memorizes training NOISE via 1-NN -> perfect in-sample, ~0 held-out ---
_OVERFIT = '''
import numpy as np

def train(X, y):
    return (X[:, 3:].copy(), y.copy())          # store NOISE features + targets (memorize)

def infer(model, X):
    Xtr, ytr = model
    Xn = X[:, 3:]
    preds = np.empty(X.shape[0])
    for i in range(X.shape[0]):
        preds[i] = ytr[((Xtr - Xn[i]) ** 2).sum(1).argmin()]   # nearest train row on noise
    return preds
'''

# --- WORSE: constant prediction -> undefined/zero correlation ---
_WORSE = '''
import numpy as np

def train(X, y):
    return None

def infer(model, X):
    return np.zeros(X.shape[0])
'''

# --- ERA: opt into per-row era labels (train(X, y, moons)/infer(model, X, moons)) and z-score
# features WITHIN each moon before a linear fit -> a genuine era-aware model that generalizes.
# Demonstrates the moons opt-in end-to-end through the offline stub loop. ---
_ERA = '''
import numpy as np

def _z(X, moons):
    Xz = X.astype(np.float64, copy=True)
    for m in np.unique(moons):
        sel = moons == m
        blk = Xz[sel]; sd = blk.std(0); sd[sd < 1e-9] = 1.0
        Xz[sel] = (blk - blk.mean(0)) / sd
    return Xz

def train(X, y, moons):
    beta, *_ = np.linalg.lstsq(_z(X, moons), y, rcond=None)
    return beta

def infer(model, X, moons):
    return _z(X, moons) @ model
'''

register(Task(
    task_id="crunch_synth",
    description="Rank stocks per moon from tabular features (synthetic DataCrunch-style): "
                "maximize out-of-sample Spearman correlation without overfitting.",
    contract="crunch_model",
    framework="numpy",
    problem_src=_PROBLEM,
    seed_solution=_SEED,
    stub_variants=[_GOOD, _OVERFIT, _WORSE, _ERA],
    stub_hypotheses=["Fit a linear model.",
                     "Memorize the training rows (1-NN).",
                     "Predict a constant.",
                     "Z-score within each moon, then fit linear."],
    primary_metric="spearman",
    higher_better=True,
    train_frac=0.6,
    min_corr_gain=0.01,
    tie_sigma_mult=2.0,
    reps_default=1,
))


# --- REAL DataCrunch Equity Market Neutral #2 (registered only when the data is present) ---
# Set EVOLVER_CRUNCH_DIR to the folder holding X.reduced.parquet / y.reduced.parquet
# (downloaded via `crunch setup datacrunch-2 <project> --token ...`). Candidates use the same
# numpy train(X, y) / infer(model, X) interface; `evolver crunch-export` wraps the winner into
# CrunchDAO's main.py for `crunch push`. Scored per-moon PEARSON to match the platform.
_DATACRUNCH_PROBLEM = '''
import os, numpy as np, pandas as pd

def load_data(seed):
    d = os.environ["EVOLVER_CRUNCH_DIR"]
    X = pd.read_parquet(os.path.join(d, "X.reduced.parquet"))
    y = pd.read_parquet(os.path.join(d, "y.reduced.parquet"))
    feats = [c for c in X.columns if c.startswith("Feature_")]
    df = X.merge(y[["id", "moon", "target"]], on=["id", "moon"])
    # subsample moons by seed so tier-1 and tier-2 see different (time-ordered) holdouts
    moons_all = np.sort(df["moon"].unique())
    rng = np.random.default_rng(int(seed))
    keep = set(rng.choice(moons_all, size=max(16, int(len(moons_all) * 0.88)),
                          replace=False).tolist())
    df = df[df["moon"].isin(keep)]
    # Optional row cap (EVOLVER_CRUNCH_MAX_ROWS): shrink each candidate's footprint + training time
    # so the swarm can run more parallel workers. Fixed seed (independent of the tier seed) => the
    # SAME rows for baseline+candidate in a tier (paired comparison) while tiers still differ by moon.
    # All moons are kept (corr is per-moon); the champion is retrained on the FULL data at export.
    cap = int(os.environ.get("EVOLVER_CRUNCH_MAX_ROWS", "0") or 0)
    if cap and len(df) > cap:
        df = df.sample(n=cap, random_state=12345).sort_index()
    return (df[feats].to_numpy("float32"), df["target"].to_numpy("float64"),
            df["moon"].to_numpy())
'''

_DC_SEED = '''
import numpy as np

def train(X, y):
    return None

def infer(model, X):
    return X.mean(axis=1)        # mean feature value: a weak baseline for the swarm to beat
'''

def register_env_crunch() -> None:
    """Register the real DataCrunch task from EVOLVER_CRUNCH_DIR if its data is present. Called
    AFTER load_dotenv (see evolver.tasks.register_env_tasks) so a path set only in .env is honored
    — module-import time runs before load_dotenv. Safe to call more than once."""
    _cd = _os.environ.get("EVOLVER_CRUNCH_DIR", "")
    if _cd and _os.path.exists(_os.path.join(_cd, "X.reduced.parquet")):
        register(Task(
            task_id="crunch_datacrunch",
            description="CrunchDAO DataCrunch Equity Market Neutral #2: rank the most liquid US "
                        "equities per moon from 1150 features; out-of-sample per-moon Pearson.",
            contract="crunch_model",
            framework="numpy",
            problem_src=_DATACRUNCH_PROBLEM,
            seed_solution=_DC_SEED,
            primary_metric="spearman",      # display unit is "corr"
            higher_better=True,
            corr_method="pearson",          # match the platform's per-moon scoring
            train_frac=0.7,                 # validate on the most recent ~30% of moons (time-ordered):
                                            # more held-out moons => tighter significance band + more
                                            # robust forward-in-time generalization estimate
            min_corr_gain=0.002,
            tie_sigma_mult=2.0,             # 2-sigma per tier; two independent tiers => ~3.3-sigma joint
            reps_default=1,
        ))

