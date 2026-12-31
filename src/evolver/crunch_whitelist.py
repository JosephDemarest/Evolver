"""Import-name whitelist for CrunchDAO datacrunch-2 submissions.

Source: hub.crunchdao.com/competitions/datacrunch-2/resources/whitelisted-libraries
(the *Aliases* / import-name column). A submitted `main.py` may only ``import`` names on
this list (plus the Python standard library); anything else is rejected by ``crunch push``.

Docker sandbox mode (the default) is protected independently of this module: the image
installs a small, FIXED set of packages at build time (see the Dockerfile) and runs candidates
with `--network none`, so a docker-mode candidate cannot import anything beyond that pre-baked
set plus the standard library — this module is never consulted there and isn't needed to be.
`EVOLVER_SANDBOX=subprocess` mode has no such install/network restriction (a candidate can
import anything on the host's Python environment), so the harness (`evolver.tasks._harness`)
also calls `offlist_imports` at runtime for the `crunch_model` contract in that mode — see
`_harness.py`'s crunch_model child functions.

This module itself is an EXPORT-TIME LINTER, not a runtime sandboxing control: it re-checks the
small set of names CrunchDAO's own `crunch push` will accept, at the `evolver crunch-export`
boundary — the one place a mistake would cost a daily submission slot.

This is a generous, curated subset of the full 547-row list, covering every library the
swarm can plausibly produce (tabular / quant / time-series ML). If you whitelist-request a
new library on the competition page, add its import alias here.
"""
from __future__ import annotations

import ast
import sys

WHITELIST_ALIASES: frozenset[str] = frozenset({
    # --- core numerics / data ---
    "numpy", "pandas", "scipy", "joblib", "sklearn", "statsmodels", "patsy",
    "pyarrow", "polars", "dask", "distributed", "duckdb", "numba", "llvmlite",
    "cython", "sympy", "mpmath", "networkx", "xarray", "zarr", "tables", "h5py",
    "fastparquet", "bottleneck", "narwhals", "threadpoolctl", "cloudpickle", "dill",
    "multiprocess", "sortedcontainers", "toolz",
    # --- gradient boosting / trees ---
    "lightgbm", "xgboost", "catboost", "ngboost", "gpboost", "pgbm", "warpgbm",
    "rgf", "snapml", "treelite", "lleaves", "tl2cgen", "ydf", "bartz", "cybooster",
    "tensorflow_decision_forests", "lineartree", "mlsauce", "nnetsauce",
    # --- deep learning (tabular-relevant) ---
    "torch", "torchmetrics", "torchvision", "tensorflow", "keras", "keras_nlp",
    "jax", "jaxlib", "flax", "optax", "equinox", "tabpfn", "tabpfn_extensions",
    "pytorch_tabnet", "pytorch_tabular", "mambular", "tabm", "pytabkit",
    "rtdl_num_embeddings", "skorch", "pytorch_lightning", "lightning", "tabdpt",
    "kan", "gpytorch", "pyro", "transformers",
    # --- hyperparameter / automl ---
    "optuna", "optuna_integration", "hyperopt", "flaml", "autogluon", "pycaret",
    "supervised", "tpot", "nevergrad", "cmaes", "skopt", "sigopt", "ray",
    # --- feature engineering / selection / explainability ---
    "feature_engine", "featurewiz", "mlxtend", "sklego", "imblearn", "boruta",
    "BorutaShap", "shap", "captum", "umap", "hdbscan", "skfeature", "pacmap",
    "treeple", "featuretools",
    # --- conformal / uncertainty ---
    "mapie", "crepes", "puncc", "online_cp", "conformal_tights", "deel",
    # --- time series ---
    "sktime", "darts", "statsforecast", "neuralforecast", "skforecast", "prophet",
    "pmdarima", "tslearn", "tsfresh", "tsfel", "ruptures", "river", "kats", "gluonts",
    "pykalman", "arch", "linearmodels", "hmmlearn", "pyts", "stumpy", "antropy",
    "skchange", "functime", "nolds",
    # --- optimization / stats math ---
    "cvxpy", "clarabel", "cvxpylayers", "pingouin", "dcor", "pygam", "semopy",
    # --- common utility imports ---
    "tqdm", "pydantic", "requests", "yaml", "loguru", "rich", "typer", "dateutil",
    "pytz", "tenacity", "psutil", "einops", "attrs", "tabulate",
    # --- crunch's own toolkit ---
    "crunch", "crunch_cli", "crunch_convert", "centimators",
})

_STDLIB: frozenset[str] = frozenset(getattr(sys, "stdlib_module_names", ())) | {"__future__"}


_SYNTAX_ERROR_MARKER = "<syntax-error>"
_DYNAMIC_IMPORT_MARKER = "<dynamic-import>"

# Functions whose use means an import (or arbitrary code) can be resolved at RUNTIME, bypassing
# the static whitelist. We flag any *call* to one of these names — see the limitation note below.
_DYNAMIC_IMPORT_CALLS: frozenset[str] = frozenset({
    "import_module",   # importlib.import_module(...)
    "__import__",      # the builtin
    "exec", "eval",    # can run `import <anything>` from a string
})


def offlist_imports(src: str) -> list[str]:
    """Sorted import names in ``src`` that are neither whitelisted nor stdlib, FAIL-CLOSED.

    Parses with ``ast`` (never executes the source). Relative imports (``from . import x``)
    are skipped — they resolve inside the submission package. Returns ``[]`` (clean) only when
    every static import is allowed and no dynamic-import escape hatch is used.

    The caller (``evolver crunch`` export) blocks on a truthy result, so this is deliberately
    fail-closed at both edges:
      * a champion that won't even PARSE returns a non-empty, non-importable sentinel
        (``["<syntax-error>"]``) rather than ``[]`` — an unparseable file must not read as clean.
      * a call to a dynamic-import primitive (``importlib.import_module``, ``__import__``,
        ``exec``/``eval``) adds a ``"<dynamic-import>"`` marker, since those can pull in an
        unlisted library at runtime where static analysis can't see the name.

    Limitation: dynamic-import detection is name-based (any call to ``import_module`` /
    ``__import__`` / ``exec`` / ``eval``), so it can't resolve WHICH module is imported and may
    over-flag a benign call. That's the safe direction here — a flagged champion can still be
    submitted with ``--allow-unlisted`` after a human checks it. It does NOT catch indirection
    that hides those names (e.g. ``getattr(importlib, 'import_module')`` or an aliased builtin).
    """
    try:
        tree = ast.parse(src)
    except SyntaxError:
        # FAIL-CLOSED: an unparseable champion must block (caller does `if offlist:`), not pass.
        return [_SYNTAX_ERROR_MARKER]
    roots: set[str] = set()
    markers: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
        elif isinstance(node, ast.Call) and _is_dynamic_import_call(node.func):
            markers.add(_DYNAMIC_IMPORT_MARKER)
    off = {r for r in roots if r and r not in WHITELIST_ALIASES and r not in _STDLIB}
    return sorted(off | markers)


def _is_dynamic_import_call(func: ast.expr) -> bool:
    """True if a call target is a dynamic-import primitive (by name or attribute)."""
    if isinstance(func, ast.Name):                  # __import__(...), exec(...), eval(...)
        return func.id in _DYNAMIC_IMPORT_CALLS
    if isinstance(func, ast.Attribute):             # importlib.import_module(...)
        return func.attr in _DYNAMIC_IMPORT_CALLS
    return False
