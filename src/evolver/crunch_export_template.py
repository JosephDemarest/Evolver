"""The CrunchDAO `main.py` that `evolver crunch-export` writes.

Champions are embedded as source and exec'd, so the generated file is self-contained: the submission
environment has no `evolver` package.
"""
from __future__ import annotations

_SINGLE = '''"""Evolver champion - auto-generated CrunchDAO submission (do not edit by hand)."""
import inspect
import os
import joblib
import numpy as np

# The evolved champion's numpy train / infer, embedded verbatim. A champion may opt into per-row
# era labels by declaring a `moons` parameter (train(X, y, moons) / infer(model, X, moons)); the
# wrappers below pass the moon column only then, so a frozen train(X, y) champion is unchanged.
_USER_SRC = __USER_SRC__
_ns: dict = {}
exec(compile(_USER_SRC, "<champion>", "exec"), _ns)
_train, _infer = _ns["train"], _ns["infer"]


def _feats(X):
    return [c for c in X.columns if c.startswith("Feature_")]


def _wants_moons(fn):
    try:
        p = inspect.signature(fn).parameters.get("moons")
    except (TypeError, ValueError):
        return False
    return p is not None and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)


def train(X_train, y_train, model_directory_path):
    kw = {"moons": X_train["moon"].to_numpy()} if _wants_moons(_train) else {}
    model = _train(X_train[_feats(X_train)].to_numpy("float32"),
                   y_train["target"].to_numpy("float64"), **kw)
    joblib.dump(model, os.path.join(model_directory_path, "model.joblib"))


def infer(X_test, model_directory_path):
    model = joblib.load(os.path.join(model_directory_path, "model.joblib"))
    feats = X_test[_feats(X_test)].to_numpy("float32")
    out = X_test[["id", "moon"]].copy()
    if _wants_moons(_infer):
        # Era-aware champion: call ONE moon at a time -- identical to local verification (which
        # loops per val moon) and to CrunchDAO's documented one-moon-per-iteration contract. This
        # holds even if the platform ever batched moons into a single call, so a champion that
        # assumes a single era per call (era = moons[0]) can never silently diverge from how it
        # was verified. A frozen 2-arg champion keeps the single full-batch call below.
        moons_col = X_test["moon"].to_numpy()
        pred = np.empty(feats.shape[0], dtype=float)
        for m in np.unique(moons_col):
            sel = moons_col == m
            pred[sel] = np.asarray(_infer(model, feats[sel], moons=moons_col[sel]),
                                   dtype=float).ravel()
    else:
        pred = np.asarray(_infer(model, feats), dtype=float).ravel()
    out["prediction"] = np.clip(pred, -1.0, 1.0)
    return out
'''


_ENSEMBLE = '''"""Evolver ensemble - auto-generated CrunchDAO submission (do not edit by hand).

Rank-averages the top-K evolved champions per moon: each model predicts, its predictions are
converted to a rank-fraction in [0,1] within the moon, and the fractions are averaged. Ordering is
what the metric scores; a model emitting non-finite values contributes a neutral 0.5.
"""
import inspect
import os
import joblib
import numpy as np

# One namespace per champion source; each defines train/infer (optionally era-aware via `moons`).
_USER_SRCS = __USER_SRCS__
_MODELS = []
for _src in _USER_SRCS:
    _ns: dict = {}
    exec(compile(_src, "<champion>", "exec"), _ns)
    _MODELS.append(_ns)


def _feats(X):
    return [c for c in X.columns if c.startswith("Feature_")]


def _wants_moons(fn):
    try:
        p = inspect.signature(fn).parameters.get("moons")
    except (TypeError, ValueError):
        return False
    return p is not None and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)


def _rankfrac(p):
    """Predictions -> rank-fraction in [0,1] (stable sort). A non-finite/degenerate model is
    neutralized to 0.5 so it cannot corrupt the averaged ranking."""
    p = np.asarray(p, dtype=float).ravel()
    n = p.size
    if n < 2 or not np.all(np.isfinite(p)):
        return np.full(n, 0.5)
    order = p.argsort(kind="mergesort")
    ranks = np.empty(n, dtype=float)
    ranks[order] = np.arange(n, dtype=float)
    return ranks / (n - 1)


def train(X_train, y_train, model_directory_path):
    Xn = X_train[_feats(X_train)].to_numpy("float32")
    yn = y_train["target"].to_numpy("float64")
    fitted = []
    for ns in _MODELS:
        kw = {"moons": X_train["moon"].to_numpy()} if _wants_moons(ns["train"]) else {}
        fitted.append(ns["train"](Xn, yn, **kw))
    joblib.dump(fitted, os.path.join(model_directory_path, "model.joblib"))


def infer(X_test, model_directory_path):
    fitted = joblib.load(os.path.join(model_directory_path, "model.joblib"))
    feats = X_test[_feats(X_test)].to_numpy("float32")
    moons_col = X_test["moon"].to_numpy()
    pred = np.empty(feats.shape[0], dtype=float)
    for m in np.unique(moons_col):          # per moon: parity with local + one-moon-per-iteration
        sel = moons_col == m
        Xm, mm = feats[sel], moons_col[sel]
        acc = np.zeros(int(sel.sum()), dtype=float)
        for ns, model in zip(_MODELS, fitted):
            kw = {"moons": mm} if _wants_moons(ns["infer"]) else {}
            acc += _rankfrac(ns["infer"](model, Xm, **kw))
        pred[sel] = acc / len(_MODELS)      # mean rank-fraction, already in [0,1]
    out = X_test[["id", "moon"]].copy()
    out["prediction"] = np.clip(pred, -1.0, 1.0)
    return out
'''


def render_single(src: str) -> str:
    """main.py wrapping one champion."""
    return _SINGLE.replace("__USER_SRC__", repr(src))


def render_ensemble(srcs: list[str]) -> str:
    """main.py rank-averaging several champions."""
    return _ENSEMBLE.replace("__USER_SRCS__", repr(srcs))
