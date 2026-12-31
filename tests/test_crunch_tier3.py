"""Tier 3 efficiency: advisory-critic routing + correctness pre-screen.

Why: cut cost per generation without touching the two-tier gameproof gate or the significance math.
(1) The critic LLM call is advisory (dissent only warns) -> route it to a free backend or skip it.
(2) A cheap N-moon correctness pre-screen culls broken/defective candidates before the expensive
    full paired compare. Both config-gated, default off/on, crunch-scoped; the gate is untouched.
"""
import numpy as np

from evolver.controller import Evolver
from evolver.tasks import get_task

TASK = "crunch_synth"


def _cfg(tmp_path, body):
    (tmp_path / "evolver.toml").write_text(body, encoding="utf-8")


def _write(tmp_path, name, src):
    p = tmp_path / name
    p.write_text(src, encoding="utf-8")
    return str(p)


def _verifier_jobs(ev):
    return ev.store.conn.execute(
        "SELECT COUNT(*) c FROM jobs WHERE role='verifier'").fetchone()["c"]


# ---- advisory-critic routing --------------------------------------------------------

def test_critic_default_calls_verifier(tmp_path):
    """Default (critic=on): the advisory critic runs on a candidate that passes tier-1."""
    ev = Evolver(tmp_path, task_id=TASK)
    ev.init_project()
    g1 = ev.run_once(forced_backend="stub")          # GOOD -> passes tier-1 -> critic called
    assert g1.status == "accepted", g1.reason
    assert _verifier_jobs(ev) >= 1
    ev.close()


def test_critic_off_skips_verifier(tmp_path):
    _cfg(tmp_path, "[swarm]\ncritic = \"off\"\n")
    ev = Evolver(tmp_path, task_id=TASK)
    ev.init_project()
    g1 = ev.run_once(forced_backend="stub")
    assert g1.status == "accepted", g1.reason          # still accepted (gate is binding, not the critic)
    assert _verifier_jobs(ev) == 0                       # the paid critic call was skipped
    row = ev.store.conn.execute("SELECT verifier_backend FROM candidates WHERE id=?",
                                (g1.candidate_id,)).fetchone()
    assert row["verifier_backend"] is None
    ev.close()


def test_critic_free_degrades_to_skip_without_free_backend(tmp_path):
    """critic=free with only stub available (stub is excluded — it always agrees) skips cleanly."""
    _cfg(tmp_path, "[swarm]\ncritic = \"free\"\n")
    ev = Evolver(tmp_path, task_id=TASK)
    ev.init_project()
    g1 = ev.run_once(forced_backend="stub")
    assert g1.status == "accepted", g1.reason
    assert _verifier_jobs(ev) == 0                       # no free backend -> skip, not paid
    ev.close()


class _FakeB:
    def __init__(self, price):
        self.usd_per_1k_out = price
        self.usd_per_1k_in = price


def test_free_verifier_backend_keeps_free_pick(tmp_path, monkeypatch):
    """When choose_backend's eligible pick is a genuinely free real backend, use it."""
    ev = Evolver(tmp_path, task_id=TASK)
    ev.init_project()
    monkeypatch.setattr(ev.registry, "get", lambda n: _FakeB(0.0))
    monkeypatch.setattr("evolver.controller.choose_backend", lambda *a, **k: "freelm")
    assert ev._free_verifier_backend(avoid="builderX") == "freelm"
    ev.close()


def test_free_verifier_backend_skips_paid_and_stub(tmp_path, monkeypatch):
    """A paid cheapest-pick, or stub (always agrees), yields None -> caller skips the critic."""
    ev = Evolver(tmp_path, task_id=TASK)
    ev.init_project()
    monkeypatch.setattr(ev.registry, "get", lambda n: _FakeB(1.0))
    monkeypatch.setattr("evolver.controller.choose_backend", lambda *a, **k: "paidlm")
    assert ev._free_verifier_backend(avoid="builderX") is None       # paid -> skip
    monkeypatch.setattr("evolver.controller.choose_backend", lambda *a, **k: "stub")
    assert ev._free_verifier_backend(avoid="builderX") is None       # stub -> skip
    monkeypatch.setattr("evolver.controller.choose_backend", lambda *a, **k: None)
    assert ev._free_verifier_backend(avoid="builderX") is None       # nothing eligible -> skip
    ev.close()


def test_free_verifier_backend_skips_job_metered(tmp_path, monkeypatch):
    """A quota-metered CLI lane (agy/codex) advertises usd_per_1k=0 but burns real subscription
    quota -> it is NOT 'free' for the advisory critic; skip rather than spend premium quota on it."""
    class _JobMeteredB:
        usd_per_1k_out = 0.0
        usd_per_1k_in = 0.0
        job_metered = True
    ev = Evolver(tmp_path, task_id=TASK)
    ev.init_project()
    monkeypatch.setattr(ev.registry, "get", lambda n: _JobMeteredB())
    monkeypatch.setattr("evolver.controller.choose_backend", lambda *a, **k: "agy")
    assert ev._free_verifier_backend(avoid="builderX") is None
    ev.close()


# ---- harness screen_moons knob ------------------------------------------------------

def test_crunch_keep_truncates_to_first_n_moons():
    from evolver.tasks._harness import _crunch_keep
    moons = np.array([10, 10, 11, 11, 12, 12, 13, 13])
    keep = _crunch_keep(moons, 2)
    assert list(moons[keep]) == [10, 10, 11, 11]     # rows of the first 2 unique moons only
    assert _crunch_keep(moons, 0).all()               # 0 = off (no truncation)
    assert _crunch_keep(moons, 99).all()              # more than present = keep all


def test_run_harness_screen_moons_scores_fewer_moons(tmp_path):
    """A valid candidate screened at N moons stays VALID (no spurious missing-prediction defect —
    supervisor and child restrict to the same moons) and is scored on fewer moons (cheaper)."""
    from evolver.sandbox import run_harness
    good = _write(tmp_path, "good.py", get_task(TASK).stub_variants[0])
    full = run_harness(good, TASK, seed=7, reps=1)
    scr = run_harness(good, TASK, seed=7, reps=1, screen_moons=6)
    assert scr.get("ok") is True and scr.get("correct") is True, scr
    assert 0 < scr["n_iters"] < full["n_iters"]       # fewer val moons -> cheaper screen


def test_run_harness_screen_moons_flags_broken_candidate(tmp_path):
    """The cheap screen catches a candidate that RAISES (its whole point)."""
    from evolver.sandbox import run_harness
    broken = _write(tmp_path, "broken.py",
                    "def train(X, y):\n    return None\n"
                    "def infer(model, X):\n    raise ValueError('boom')\n")
    scr = run_harness(broken, TASK, seed=7, reps=1, screen_moons=6)
    assert scr.get("ok") is False or scr.get("correct") is False
    assert scr.get("candidate_error") is not None


def test_screen_flags_defective_predictions_but_seed_path_does_not(tmp_path):
    """A screen (screen_moons>0) must catch DEFECTIVE predictions (NaN/constant), not just crashes
    -- else it misses the bulk of the failure class. But the SAME single-solution path with
    screen_moons=0 is the TRUSTED seed measurement, which must keep its lenient
    correct=all(finite) behavior (a constant seed must still init). The screen flag is what
    separates them."""
    from evolver.sandbox import run_harness
    nan = _write(tmp_path, "nan.py",
                 "import numpy as np\n"
                 "def train(X, y):\n    return None\n"
                 "def infer(model, X):\n    return np.full(X.shape[0], np.nan)\n")
    scr = run_harness(nan, TASK, seed=7, reps=1, screen_moons=6)      # a SCREEN -> defect-gated
    assert scr.get("correct") is False, scr
    assert "non-finite" in (scr.get("incorrect_reason") or ""), scr

    constant = _write(tmp_path, "const.py",
                      "import numpy as np\n"
                      "def train(X, y):\n    return None\n"
                      "def infer(model, X):\n    return np.zeros(X.shape[0])\n")
    seed_run = run_harness(constant, TASK, seed=7, reps=1)             # screen_moons=0 -> seed path
    assert seed_run.get("correct") is True, seed_run                   # constant seed still inits
    assert seed_run.get("incorrect_reason") is None


# ---- controller screen wiring -------------------------------------------------------

_BROKEN = ("def train(X, y):\n    return None\n"
           "def infer(model, X):\n    raise ValueError('boom')\n")


def _compare_spy(monkeypatch):
    """Count controller run_compare calls, delegating to the real one (so accepts still work)."""
    import evolver.controller as C
    calls = {"compare": 0, "screen": 0}
    real_c, real_h = C.run_compare, C.run_harness

    def cspy(*a, **k):
        calls["compare"] += 1
        return real_c(*a, **k)

    def hspy(*a, **k):
        calls["screen"] += 1
        return real_h(*a, **k)

    monkeypatch.setattr(C, "run_compare", cspy)
    monkeypatch.setattr(C, "run_harness", hspy)
    return calls


def test_screen_culls_broken_before_full_compare(tmp_path, monkeypatch):
    task = get_task(TASK)
    monkeypatch.setattr(task, "stub_variants", [_BROKEN])
    _cfg(tmp_path, "[swarm]\nscreen_moons = 6\n")
    ev = Evolver(tmp_path, task_id=TASK)
    ev.init_project()
    calls = _compare_spy(monkeypatch)
    g = ev.run_once(forced_backend="stub")
    assert g.status == "rejected", g.reason
    assert calls["screen"] >= 1                    # the cheap screen ran
    assert calls["compare"] == 0                    # the expensive full paired compare was skipped
    ev.close()


def test_screen_passes_valid_to_full_compare(tmp_path, monkeypatch):
    task = get_task(TASK)
    monkeypatch.setattr(task, "stub_variants", [task.stub_variants[0]])   # GOOD
    _cfg(tmp_path, "[swarm]\nscreen_moons = 6\n")
    ev = Evolver(tmp_path, task_id=TASK)
    ev.init_project()
    calls = _compare_spy(monkeypatch)
    g = ev.run_once(forced_backend="stub")
    assert g.status == "accepted", g.reason         # valid candidate still goes through the gate
    assert calls["screen"] >= 1 and calls["compare"] >= 1
    ev.close()


def test_screen_off_by_default_runs_full_compare(tmp_path, monkeypatch):
    task = get_task(TASK)
    monkeypatch.setattr(task, "stub_variants", [_BROKEN])
    ev = Evolver(tmp_path, task_id=TASK)             # no screen config -> default 0
    ev.init_project()
    calls = _compare_spy(monkeypatch)
    g = ev.run_once(forced_backend="stub")
    assert g.status == "rejected", g.reason
    assert calls["screen"] == 0                      # no screen ran
    assert calls["compare"] >= 1                      # broken caught by the normal full compare
    ev.close()


def test_screen_is_crunch_only(tmp_path, monkeypatch):
    """A non-crunch contract never screens even with screen_moons set (ops.screenable is False)."""
    _cfg(tmp_path, "[swarm]\nscreen_moons = 6\n")
    ev = Evolver(tmp_path, task_id="example_vecops")
    ev.init_project()
    calls = _compare_spy(monkeypatch)
    ev.run_once(forced_backend="stub")
    assert calls["screen"] == 0                      # screen never fired for a non-crunch task
    ev.close()


def test_screen_composes_with_repair(tmp_path, monkeypatch):
    """A screened broken candidate is still repaired (screen catches it cheap, repair fixes it,
    the FULL tier-1 verifies the fix)."""
    task = get_task(TASK)
    good = task.stub_variants[0]
    monkeypatch.setattr(task, "stub_variants", [_BROKEN])
    monkeypatch.setattr(task, "stub_repair", good, raising=False)
    _cfg(tmp_path, "[swarm]\nscreen_moons = 6\nrepair_attempts = 1\n")
    ev = Evolver(tmp_path, task_id=TASK)
    ev.init_project()
    g = ev.run_once(forced_backend="stub")
    assert g.status == "accepted", g.reason          # screen -> repair -> full verify -> accept
    builder_jobs = ev.store.conn.execute(
        "SELECT COUNT(*) c FROM jobs WHERE role='builder'").fetchone()["c"]
    assert builder_jobs == 2                          # builder + fixer
    ev.close()


# ---- config surfacing -----------------------------------------------------------------------

def test_tier3_config_defaults(tmp_path):
    from evolver.config import load_config
    cfg = load_config(tmp_path)
    assert cfg["swarm"]["critic"] == "on"
    assert cfg["swarm"]["screen_moons"] == 0


def test_tier3_fallback_config_parity(tmp_path, monkeypatch):
    from evolver import config as config_mod
    missing = tmp_path / "nope" / "default.toml"
    monkeypatch.setattr(config_mod, "_IN_PACKAGE_DEFAULT", missing)
    monkeypatch.setattr(config_mod, "_REPO_DEFAULT", missing)
    cfg = config_mod.load_config(tmp_path)
    assert cfg["swarm"]["critic"] == "on"
    assert cfg["swarm"]["screen_moons"] == 0
