"""Predictive-model contract: per-moon Spearman with held-out validation (anti-overfit).

The headline: a model that MEMORIZES (overfits) scores ~0 on held-out moons and is
rejected, while a genuinely generalizing model is accepted — the exact edge that matters
in a CrunchDAO-style tournament. Numpy-only, deterministic, CI-safe.
"""
from typer.testing import CliRunner

from evolver.cli import app
from evolver.crunch_whitelist import offlist_imports
from evolver.sandbox import run_compare
from evolver.stats import decide_gain, summarize
from evolver.tasks import get_task

TASK = "crunch_synth"
runner = CliRunner()


def _write(tmp_path, name, src):
    p = tmp_path / name
    p.write_text(src, encoding="utf-8")
    return str(p)


def _variants(tmp_path):
    t = get_task(TASK)
    return (t,
            _write(tmp_path, "seed.py", t.seed_solution),
            _write(tmp_path, "good.py", t.stub_variants[0]),
            _write(tmp_path, "overfit.py", t.stub_variants[1]),
            _write(tmp_path, "worse.py", t.stub_variants[2]))


def test_crunch_task_registered():
    t = get_task(TASK)
    assert t.contract == "crunch_model"
    assert t.primary_metric == "spearman" and t.higher_better is True


def test_good_model_beats_seed_out_of_sample(tmp_path):
    _t, seed, good, _o, _w = _variants(tmp_path)
    r = run_compare(seed, good, TASK, seed=5, reps=1)
    assert r.get("ok"), r
    assert r["correct"] is True
    b, c = summarize(r["baseline_corr"]), summarize(r["candidate_corr"])
    assert c.mean_ms > b.mean_ms + 0.1            # genuine, generalizing signal


def test_crunch_child_masks_validation_targets():
    """Findings 1-2 for crunch: the child masks the held-out targets in place before the candidate
    runs (train rows keep the real y, val rows are zeroed), so a candidate that stack-walks memory
    finds no validation target -- the real ones live only in the supervisor that scores predictions."""
    from types import SimpleNamespace

    import numpy as np

    from evolver.tasks._harness import _crunch_child_setup, _crunch_problem
    t = get_task(TASK)
    X, y_train, moons, tr, val_moons_list = _crunch_child_setup(t, SimpleNamespace(seed=5))
    real_y = np.asarray(_crunch_problem(t)(5)[1], dtype=float)
    assert len(val_moons_list) >= 1                     # something is genuinely held out
    assert np.all(y_train[~tr] == 0.0)                  # validation targets are withheld (masked)
    assert np.allclose(y_train[tr], real_y[tr])         # train targets are intact (training still works)
    assert np.any(real_y[~tr] != 0.0)                   # the REAL val targets were non-trivial (mask mattered)


def test_overfit_model_fails_on_heldout(tmp_path):
    _t, seed, _g, overfit, _w = _variants(tmp_path)
    r = run_compare(seed, overfit, TASK, seed=5, reps=1)
    assert r.get("ok"), r
    c = summarize(r["candidate_corr"])
    assert abs(c.mean_ms) < 0.1                   # memorized noise -> ~0 held-out correlation


def test_decide_gain_is_paired_and_directional():
    base = summarize([0.0, 0.01, -0.01, 0.0, 0.005])
    cand = summarize([0.40, 0.42, 0.38, 0.41, 0.39])
    assert decide_gain(base, cand, min_gain=0.01)["significant"]          # real gain
    assert not decide_gain(cand, base, min_gain=0.01)["significant"]      # reverse: no gain


# ---- import whitelist guard (export/submission boundary) ----

def test_offlist_imports_clean_passes():
    # only whitelisted + stdlib names → empty (caller treats empty as OK)
    assert offlist_imports("import numpy as np\nimport os\nfrom pandas import DataFrame\n") == []


def test_offlist_imports_flags_unlisted():
    off = offlist_imports("import numpy\nimport definitely_not_whitelisted\n")
    assert "definitely_not_whitelisted" in off


def test_offlist_imports_syntax_error_fails_closed():
    # A champion that won't even parse must NOT be treated as clean (fail-OPEN); the caller's
    # `if offlist:` must block it. So we return a non-empty, non-importable sentinel.
    off = offlist_imports("def main(  : pass\n")          # invalid syntax
    assert off, "syntax error must produce a non-empty (blocking) offlist"
    assert any("syntax" in m for m in off)


def test_offlist_imports_flags_dynamic_import():
    # Dynamic imports dodge the static whitelist; flag them so they can't slip an unlisted lib in.
    assert any("dynamic" in m for m in offlist_imports("import importlib\n"
                                                       "m = importlib.import_module('os')\n"))
    assert any("dynamic" in m for m in offlist_imports("mod = __import__('numpy')\n"))
    assert any("dynamic" in m for m in offlist_imports("exec('import numpy')\n"))


def test_crunch_loop_offline(tmp_path):
    """End-to-end: GOOD accepted, OVERFIT rejected on held-out, WORSE rejected."""
    from evolver.controller import Evolver

    ev = Evolver(tmp_path, task_id=TASK)
    ev.init_project()
    g1 = ev.run_once(forced_backend="stub")       # GOOD -> generalizes -> accepted
    assert g1.status == "accepted", g1.reason
    g2 = ev.run_once(forced_backend="stub")       # OVERFIT -> ~0 held-out -> rejected
    assert g2.status == "rejected", g2.reason
    g3 = ev.run_once(forced_backend="stub")       # WORSE -> ~0 -> rejected
    assert g3.status == "rejected", g3.reason
    assert ev.store.total_spent_usd() == 0.0
    ev.close()


def test_crunch_synth_cli_init_and_run(tmp_path):
    """The one surface test_crunch_loop_offline doesn't cover: the bare CLI entrypoint itself
    (`evolver init`/`evolver run`, as opposed to calling Evolver's Python API directly). --workers 1
    keeps this on the sequential single-worker path (no real thread pool / autosize dependency)."""
    r = runner.invoke(app, ["init", "--project", str(tmp_path), "--task", "crunch_synth"])
    assert r.exit_code == 0, r.output
    r = runner.invoke(app, ["run", "--project", str(tmp_path), "--task", "crunch_synth",
                            "--backend", "stub", "--loops", "1", "--workers", "1"])
    assert r.exit_code == 0, r.output


# ---- import whitelist guard, ENFORCED at harness runtime (subprocess mode) ----
#
# crunch_whitelist.offlist_imports() was, until now, consulted ONLY at the human-operated
# `evolver crunch-export` CLI step (see cli.py) -- never on the live measure/accept path. Docker
# mode is incidentally protected regardless (a fixed, small set of packages baked into the image
# at build time, plus --network none: sandbox.py Dockerfile lines 34-38), but EVOLVER_SANDBOX=subprocess
# (the live default absent Docker) has no import constraint at all: a crunch_model candidate can
# import anything on the host's full Python environment. These tests drive a real candidate through
# the harness end-to-end (never call offlist_imports directly) so they exercise the actual gap.
#
# `pytest` is used as the "unlisted" import: it is guaranteed importable in the very same
# interpreter the harness subprocess re-execs (sys.executable), off crunch_whitelist.WHITELIST_ALIASES,
# and inert to merely import -- so a rejection can only be the whitelist guard, never an unrelated
# ModuleNotFoundError or a side effect of importing it.
_UNLISTED_IMPORT_SOLUTION = '''
import numpy as np
import pytest  # not on WHITELIST_ALIASES -- must be rejected in subprocess mode

def train(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta

def infer(model, X):
    return X @ model
'''

_WHITELISTED_ONLY_SOLUTION = """
import numpy as np

def train(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta

def infer(model, X):
    return X @ model
"""


def test_unlisted_import_rejected_in_subprocess_mode(tmp_path, monkeypatch):
    """A crunch_model candidate importing an unlisted library must be rejected by the
    harness itself in subprocess mode, not silently accepted because offlist_imports() is only
    ever consulted at the (human-operated, --allow-unlisted-able) export step."""
    from evolver.sandbox import run_harness

    monkeypatch.setenv("EVOLVER_SANDBOX", "subprocess")
    sol = _write(tmp_path, "unlisted.py", _UNLISTED_IMPORT_SOLUTION)
    r = run_harness(sol, TASK, seed=5, reps=1)
    assert r.get("ok") is False, f"expected rejection, got: {r}"
    assert "whitelist" in (r.get("error") or "").lower(), f"expected a whitelist-related reason, got: {r}"
    assert "pytest" in (r.get("error") or ""), f"expected the offending import named, got: {r}"


def test_unlisted_import_rejected_in_compare_mode(tmp_path, monkeypatch):
    """Same gap, compare mode (the actual accept/reject path): an unlisted import on EITHER side
    (baseline -- a prior accepted champion is candidate-authored code too, not human-vetted -- or
    solution) must be rejected."""
    from evolver.sandbox import run_compare

    monkeypatch.setenv("EVOLVER_SANDBOX", "subprocess")
    seed = _write(tmp_path, "seed.py", get_task(TASK).seed_solution)
    unlisted = _write(tmp_path, "unlisted.py", _UNLISTED_IMPORT_SOLUTION)
    r = run_compare(seed, unlisted, TASK, seed=5, reps=1)
    assert r.get("ok") is False, f"expected rejection, got: {r}"
    assert "whitelist" in (r.get("error") or "").lower(), f"expected a whitelist-related reason, got: {r}"


def test_whitelisted_only_import_not_rejected(tmp_path, monkeypatch):
    """No false positive: a candidate importing ONLY whitelisted names (here, just numpy) must run
    through untouched by the new guard -- same GOOD-shaped model as elsewhere in this file."""
    from evolver.sandbox import run_harness

    monkeypatch.setenv("EVOLVER_SANDBOX", "subprocess")
    sol = _write(tmp_path, "clean.py", _WHITELISTED_ONLY_SOLUTION)
    r = run_harness(sol, TASK, seed=5, reps=1)
    assert r.get("ok") is True, f"expected acceptance (no unlisted import), got: {r}"


def test_unlisted_import_not_checked_outside_crunch_model_contract(tmp_path, monkeypatch):
    """Scope guard: the whitelist is CrunchDAO-specific (crunch_model only). A `function`-contract
    candidate importing the SAME off-whitelist name that gets rejected above must run through
    untouched on a non-crunch task -- proves the guard doesn't leak into other contract types
    (which have never had, and don't need, any import restriction)."""
    from evolver.sandbox import run_harness
    from evolver.tasks import all_tasks

    other_task_id = next(tid for tid, t in all_tasks().items() if t.contract != "crunch_model")
    assert other_task_id == "example_vecops"          # sanity: this is the numpy/function task we assume below

    monkeypatch.setenv("EVOLVER_SANDBOX", "subprocess")
    src = (
        "import pytest  # off the crunch whitelist -- irrelevant here, not a crunch_model task\n"
        "def run(X):\n"
        "    return X\n"
    )
    sol = _write(tmp_path, "passthrough.py", src)
    r = run_harness(sol, other_task_id, seed=5, reps=1, mode="correctness")
    # The passthrough is judged WRONG by example_vecops' own reference (it doesn't standardize) --
    # that is a normal correctness failure, not a harness-level rejection. The guard must be
    # invisible here: ok stays True and no whitelist-flavored error ever appears.
    assert r.get("ok") is True, f"non-crunch_model contract must run through the harness normally, got: {r}"
    assert r.get("correct") is False, f"unrelated sanity check: passthrough should fail correctness, got: {r}"
    assert "whitelist" not in (r.get("error") or "").lower(), (
        f"non-crunch_model contract must never be touched by the whitelist guard, got: {r}"
    )
