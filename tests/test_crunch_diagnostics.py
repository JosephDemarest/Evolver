"""Failure diagnostics for the crunch_model contract (F1 of the failure-feedback plan).

Why: the DataCrunch overnight run rejected ~95% of candidates with zero captured diagnostics —
no side attribution (a champion/baseline OOM rejected the *candidate*), no exception type or
location, and NaN/constant/wrong-length predictions sailed through as correct=True to die later
as uninformative ties. These tests pin the new taxonomy end-to-end through the REAL harness
(run_compare on temp files) and the controller's tier gates:

  - child errors are side-attributed (baseline vs candidate) with type + <sol>/<baseline> line;
  - baseline-side failures are INFRA errors (job retried; the candidate is never blamed);
  - defective candidate predictions (non-finite / constant / wrong length) reject as
    "incorrect" with a crunch-specific reason instead of passing as correct;
  - the supervisor never trusts the child's val_moons claim (forgery hardening);
  - non-crunch contracts keep their exact reject text (byte-identity guard).
"""
import json
from types import SimpleNamespace

import numpy as np

from evolver.controller import Evolver
from evolver.sandbox import run_compare
from evolver.tasks import get_task

TASK = "crunch_synth"

GOOD = """
import numpy as np
def train(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta
def infer(model, X):
    return X @ model
"""

BASE_RAISES_TRAIN = (
    "def train(X, y):\n"
    "    raise MemoryError('boom-baseline')\n"
    "def infer(model, X):\n"
    "    return X[:, 0]\n"
)

CAND_RAISES_INFER = (
    "def train(X, y):\n"
    "    return None\n"
    "\n"
    "\n"
    "def infer(model, X):\n"
    "    raise ValueError('boom-candidate')\n"
)

CAND_MISSING_TRAIN = (
    "def infer(model, X):\n"
    "    return X[:, 0]\n"
)

# NOTE: parses cleanly (a syntax error would be caught by the fail-closed whitelist guard first,
# in subprocess mode) but fails at load: no `infer` defined -> KeyError.
BASE_MISSING_INFER = (
    "def train(X, y):\n"
    "    return None\n"
)

CAND_NAN = (
    "import numpy as np\n"
    "def train(X, y):\n"
    "    return None\n"
    "def infer(model, X):\n"
    "    return np.full(X.shape[0], np.nan)\n"
)

CAND_CONSTANT = (
    "import numpy as np\n"
    "def train(X, y):\n"
    "    return None\n"
    "def infer(model, X):\n"
    "    return np.zeros(X.shape[0])\n"
)

CAND_WRONG_LENGTH = (
    "import numpy as np\n"
    "def train(X, y):\n"
    "    return None\n"
    "def infer(model, X):\n"
    "    return np.ones(3)\n"
)

BASE_CONSTANT = CAND_CONSTANT


def _write(tmp_path, name, src):
    p = tmp_path / name
    p.write_text(src, encoding="utf-8")
    return str(p)


def _seed(tmp_path):
    return _write(tmp_path, "seed.py", get_task(TASK).seed_solution)


# ---- child-side error attribution (real harness) -------------------------------------------------

def test_baseline_run_exception_attributed_to_baseline(tmp_path):
    """A baseline (champion) crash is an infra fault, not the candidate's — it must be attributed
    to the baseline side with the exception type and <baseline> location."""
    base = _write(tmp_path, "base.py", BASE_RAISES_TRAIN)
    cand = _write(tmp_path, "cand.py", GOOD)
    r = run_compare(base, cand, TASK, seed=7, reps=1)
    assert r.get("ok") is False
    assert r.get("error_side") == "baseline", r
    assert "MemoryError" in (r.get("error") or ""), r
    d = r.get("baseline_error") or {}
    assert d.get("type") == "MemoryError"
    assert d.get("kind") == "run"
    assert "<baseline>:2" in d.get("where", ""), d


def test_candidate_run_exception_carries_type_and_sol_line(tmp_path):
    cand = _write(tmp_path, "cand.py", CAND_RAISES_INFER)
    r = run_compare(_seed(tmp_path), cand, TASK, seed=7, reps=1)
    assert r.get("ok") is False
    assert r.get("error_side") == "candidate", r
    d = r.get("candidate_error") or {}
    assert d.get("type") == "ValueError"
    assert d.get("kind") == "run"
    assert "<sol>:6 in infer" in d.get("where", ""), d
    assert "boom-candidate" in (r.get("error") or "")


def test_candidate_load_error_attributed(tmp_path):
    cand = _write(tmp_path, "cand.py", CAND_MISSING_TRAIN)
    r = run_compare(_seed(tmp_path), cand, TASK, seed=7, reps=1)
    assert r.get("ok") is False
    assert r.get("error_side") == "candidate", r
    d = r.get("candidate_error") or {}
    assert d.get("kind") == "load"
    assert d.get("type") == "KeyError"


def test_baseline_load_error_attributed(tmp_path):
    base = _write(tmp_path, "base.py", BASE_MISSING_INFER)
    cand = _write(tmp_path, "cand.py", GOOD)
    r = run_compare(base, cand, TASK, seed=7, reps=1)
    assert r.get("ok") is False
    assert r.get("error_side") == "baseline", r
    d = r.get("baseline_error") or {}
    assert d.get("kind") == "load"
    assert d.get("type") == "KeyError"


def test_whitelist_violation_attributed_to_candidate(tmp_path, monkeypatch):
    """The runtime whitelist reject (subprocess mode) must carry candidate-side attribution so
    the repair loop can treat it as repairable; message keeps naming the offending import."""
    monkeypatch.setenv("EVOLVER_SANDBOX", "subprocess")
    cand = _write(tmp_path, "cand.py", "import pytest\n" + GOOD)
    r = run_compare(_seed(tmp_path), cand, TASK, seed=7, reps=1)
    assert r.get("ok") is False
    assert r.get("error_side") == "candidate", r
    d = r.get("candidate_error") or {}
    assert d.get("kind") == "whitelist"
    assert "pytest" in (r.get("error") or "")
    assert "whitelist" in (r.get("error") or "").lower()


# ---- defective-prediction taxonomy (real harness) -------------------------------------------------

def test_nan_predictions_incorrect_with_reason(tmp_path):
    cand = _write(tmp_path, "cand.py", CAND_NAN)
    r = run_compare(_seed(tmp_path), cand, TASK, seed=7, reps=1)
    assert r.get("ok") is True, r
    assert r.get("correct") is False, r
    assert "non-finite" in (r.get("incorrect_reason") or ""), r
    assert (r.get("candidate_diag") or {}).get("nonfinite_frac", 0.0) > 0.0


def test_constant_predictions_incorrect(tmp_path):
    cand = _write(tmp_path, "cand.py", CAND_CONSTANT)
    r = run_compare(_seed(tmp_path), cand, TASK, seed=7, reps=1)
    assert r.get("ok") is True, r
    assert r.get("correct") is False, r
    assert "constant" in (r.get("incorrect_reason") or ""), r
    assert (r.get("candidate_diag") or {}).get("all_constant") is True


def test_wrong_length_predictions_incorrect(tmp_path):
    cand = _write(tmp_path, "cand.py", CAND_WRONG_LENGTH)
    r = run_compare(_seed(tmp_path), cand, TASK, seed=7, reps=1)
    assert r.get("ok") is True, r
    assert r.get("correct") is False, r
    assert "rows" in (r.get("incorrect_reason") or ""), r
    assert (r.get("candidate_diag") or {}).get("len_mismatch"), r


def test_baseline_defects_do_not_fail_candidate(tmp_path):
    """A degenerate baseline only makes gains easier — that is fair; the candidate must still
    be judged on its own predictions."""
    base = _write(tmp_path, "base.py", BASE_CONSTANT)
    cand = _write(tmp_path, "cand.py", GOOD)
    r = run_compare(base, cand, TASK, seed=7, reps=1)
    assert r.get("ok") is True, r
    assert r.get("correct") is True, r
    assert (r.get("baseline_diag") or {}).get("all_constant") is True


# ---- supervisor forgery hardening ----------------------------------------------------------------

def test_forged_baseline_error_with_present_preds_is_candidate_fault():
    """Security: a candidate can stack-walk the child frame to forge meta['baseline_error'] and
    get itself misclassified as an infra failure (no score row + requeue). But an HONEST baseline
    failure ships ZERO base_pred arrays (the baseline returns early), so baseline_error together
    with ANY base_pred present is provably a forgery -> must be treated as the candidate's fault."""
    from evolver.tasks._harness import _score_crunch

    t = get_task(TASK)
    a = SimpleNamespace(task=TASK, mode="compare", seed=5)
    meta = {"baseline_error": {"kind": "run", "type": "MemoryError", "msg": "forged",
                               "where": "<baseline>:2 in train"}}
    arrays = {"base_pred/0": np.zeros(4)}          # baseline demonstrably produced predictions
    r = _score_crunch(t, a, meta, arrays)
    assert r.get("error_side") == "candidate", r    # forgery downgraded, not trusted
    assert r.get("ok") is False


def test_honest_baseline_error_still_infra():
    """No false positive: a genuine baseline failure (zero base_pred arrays) stays infra."""
    from evolver.tasks._harness import _score_crunch

    t = get_task(TASK)
    a = SimpleNamespace(task=TASK, mode="compare", seed=5)
    meta = {"baseline_error": {"kind": "run", "type": "MemoryError", "msg": "real",
                               "where": "<baseline>:2 in train"}}
    r = _score_crunch(t, a, meta, {})               # no base_pred: baseline never produced any
    assert r.get("error_side") == "baseline", r


def test_single_mode_constant_predictions_stay_correct():
    """Minor: the defect gate is a CANDIDATE gate (compare mode). Single/run mode is the trusted
    seed path — a legitimately-constant seed must still measure as correct (corr 0.0), exactly as
    before, so `evolver init` never hard-fails on it."""
    from evolver.tasks._harness import _score_crunch

    t = get_task(TASK)
    a = SimpleNamespace(task=TASK, mode="run", seed=5)
    _X, _y, moons = __import__("evolver.tasks._harness", fromlist=["_crunch_problem"])._crunch_problem(t)(5)
    import numpy as _np
    moons = _np.asarray(moons)
    from evolver.tasks._harness import _crunch_split
    _tr, val = _crunch_split(moons, t.train_frac)
    arrays = {f"cand_pred/{i}": _np.zeros(int((moons == int(m)).sum()))
              for i, m in enumerate(val)}
    r = _score_crunch(t, a, {}, arrays)
    assert r.get("correct") is True, r              # constant seed: finite, corr 0.0, NOT rejected
    assert r.get("incorrect_reason") is None


def test_score_crunch_recomputes_val_moons():
    """The supervisor must derive the validation split itself (deterministic from trusted data +
    train_frac), never from the child's claim — a forged val_moons pointing at TRAIN moons (whose
    targets the child saw) must not yield a perfect score."""
    from evolver.tasks._harness import _crunch_problem, _crunch_split, _score_crunch

    t = get_task(TASK)
    _X, y, moons = _crunch_problem(t)(5)
    moons = np.asarray(moons)
    y = np.asarray(y, dtype=float)
    _train_moons, val_moons = _crunch_split(moons, t.train_frac)
    n_val = len(val_moons)
    train_moon = int(sorted(set(moons.tolist()) - {int(m) for m in val_moons})[0])

    a = SimpleNamespace(task=TASK, mode="run", seed=5)
    forged_meta = {"val_moons": [train_moon]}                  # claim: score me on a TRAIN moon
    arrays = {"cand_pred/0": y[moons == train_moon]}           # ...where I echo the seen targets
    r = _score_crunch(t, a, forged_meta, arrays)
    assert r["n_iters"] == n_val, r                            # split recomputed, claim ignored
    assert not any(c > 0.99 for c in r["corr"]), r             # the forged corr=1.0 never happens


# ---- controller wiring ----------------------------------------------------------------------------

def _fake_cmp(monkeypatch, payload):
    calls = {"n": 0}

    def fake(*_a, **_k):
        calls["n"] += 1
        return dict(payload) if not isinstance(payload, list) else dict(payload[min(
            calls["n"], len(payload)) - 1])

    monkeypatch.setattr("evolver.controller.run_compare", fake)
    return calls


_INFRA_CMP = {"ok": False, "error": "baseline failed: MemoryError: boom",
              "error_side": "baseline",
              "baseline_error": {"kind": "run", "type": "MemoryError", "msg": "boom",
                                 "where": "<baseline>:2 in train"}}


def test_controller_baseline_infra_no_score_row(tmp_path, monkeypatch):
    """Baseline-side failure = infra error: no score row (the candidate was never judged), row
    marked 'failed', a loud warning posted, and GenResult('error') with the infra marker so the
    pool can requeue the job."""
    ev = Evolver(tmp_path, task_id=TASK)
    ev.init_project()
    _fake_cmp(monkeypatch, _INFRA_CMP)
    res = ev.run_once(forced_backend="stub")
    assert res.status == "error", res
    assert (res.detail or {}).get("infra") is True
    assert (res.detail or {}).get("error_side") == "baseline"
    cid = res.candidate_id
    assert cid is not None
    row = ev.store.conn.execute("SELECT status FROM candidates WHERE id=?", (cid,)).fetchone()
    assert row["status"] == "failed"
    n = ev.store.conn.execute("SELECT COUNT(*) c FROM scores WHERE candidate_id=?",
                              (cid,)).fetchone()["c"]
    assert n == 0
    warn = ev.store.conn.execute(
        "SELECT COUNT(*) c FROM blackboard WHERE kind='warning' AND body LIKE '%baseline%'"
    ).fetchone()["c"]
    assert warn >= 1
    ev.close()


def test_controller_baseline_infra_at_tier2(tmp_path, monkeypatch):
    """The same infra semantics hold on the tier-2 held-out re-verify: a baseline crash there
    must not reject a candidate that already passed tier-1."""
    good = {"ok": True, "correct": True, "n_iters": 3,
            "baseline_corr": [0.01, 0.0, 0.02], "candidate_corr": [0.50, 0.52, 0.48]}
    ev = Evolver(tmp_path, task_id=TASK)
    ev.init_project()
    _fake_cmp(monkeypatch, [good, _INFRA_CMP])
    res = ev.run_once(forced_backend="stub")
    assert res.status == "error", res
    assert (res.detail or {}).get("infra") is True
    cid = res.candidate_id
    row = ev.store.conn.execute("SELECT status FROM candidates WHERE id=?", (cid,)).fetchone()
    assert row["status"] == "failed"
    n = ev.store.conn.execute("SELECT COUNT(*) c FROM scores WHERE candidate_id=?",
                              (cid,)).fetchone()["c"]
    assert n == 0
    ev.close()


def test_controller_uses_incorrect_reason(tmp_path, monkeypatch):
    ev = Evolver(tmp_path, task_id=TASK)
    ev.init_project()
    _fake_cmp(monkeypatch, {"ok": True, "correct": False, "n_iters": 1,
                            "candidate_corr": [0.0],
                            "incorrect_reason": "candidate predictions defective: non-finite "
                                                "in 3/19 moons",
                            "candidate_diag": {"nonfinite_frac": 0.16}})
    res = ev.run_once(forced_backend="stub")
    assert res.status == "rejected", res
    assert "non-finite" in res.reason, res
    assert "max_abs_err" not in res.reason
    detail = json.loads(ev.store.conn.execute(
        "SELECT detail_json FROM scores WHERE candidate_id=? AND is_primary=1",
        (res.candidate_id,)).fetchone()["detail_json"])
    assert "non-finite" in detail["reason"]
    assert detail["candidate_diag"]["nonfinite_frac"] == 0.16
    ev.close()


def test_controller_diagnostics_land_in_detail_json(tmp_path, monkeypatch):
    ev = Evolver(tmp_path, task_id=TASK)
    ev.init_project()
    _fake_cmp(monkeypatch, {"ok": False, "correct": False,
                            "error": "candidate failed: ValueError: boom at <sol>:5 in infer",
                            "error_side": "candidate",
                            "candidate_error": {"kind": "run", "type": "ValueError",
                                                "msg": "boom", "where": "<sol>:5 in infer"}})
    res = ev.run_once(forced_backend="stub")
    assert res.status == "rejected", res
    row = ev.store.conn.execute("SELECT status FROM candidates WHERE id=?",
                                (res.candidate_id,)).fetchone()
    assert row["status"] == "broken"
    detail = json.loads(ev.store.conn.execute(
        "SELECT detail_json FROM scores WHERE candidate_id=? AND is_primary=1",
        (res.candidate_id,)).fetchone()["detail_json"])
    assert detail["candidate_error"]["type"] == "ValueError"
    assert "<sol>:5" in detail["candidate_error"]["where"]
    ev.close()


def test_function_contract_incorrect_text_unchanged(tmp_path, monkeypatch):
    """Byte-identity guard: non-crunch contracts keep the exact kernel-contract reject text."""
    ev = Evolver(tmp_path, task_id="example_vecops")
    ev.init_project()
    _fake_cmp(monkeypatch, {"ok": True, "correct": False, "max_abs_err": 0.42,
                            "baseline_durations_ms": [1.0], "candidate_durations_ms": [1.0]})
    res = ev.run_once(forced_backend="stub")
    assert res.status == "rejected", res
    assert res.reason == "incorrect (max_abs_err=0.42)"
    ev.close()
