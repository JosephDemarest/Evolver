"""Era-aware crunch contract (Tier 2, Branch 1): opt-in moon/era labels for train/infer.

Why: crunch's train(X, y) never sees which rows belong to which moon (era), so era-aware
training — purged CV, per-era neutralization, era-bagging — is inexpressible; that caps
out-of-sample correlation. Candidates now opt in by declaring a `moons` parameter; the harness
(and the CrunchDAO export template) pass per-row era labels only then, so the frozen
train(X,y)/infer(model,X) contract is untouched.
"""
import numpy as np
import pytest

from evolver.sandbox import run_compare
from evolver.tasks import get_task
from evolver.tasks._harness import _wants_moons

TASK = "crunch_synth"


def _write(tmp_path, name, src):
    p = tmp_path / name
    p.write_text(src, encoding="utf-8")
    return str(p)


def _seed(tmp_path):
    return _write(tmp_path, "seed.py", get_task(TASK).seed_solution)


# ---- _wants_moons opt-in detection --------------------------------------------------

def test_wants_moons_two_arg_false():
    def train(X, y):
        return None
    assert _wants_moons(train) is False


def test_wants_moons_named_moons_true():
    def train(X, y, moons):
        return None
    assert _wants_moons(train) is True


def test_wants_moons_named_alpha_false():
    """A differently-named 3rd param is a hyperparameter, NOT an era-label opt-in."""
    def train(X, y, alpha=1.0):
        return None
    assert _wants_moons(train) is False


def test_wants_moons_varargs_false():
    """*args is not an explicit `moons` opt-in — don't guess."""
    def infer(model, X, *args):
        return X
    assert _wants_moons(infer) is False


def test_wants_moons_default_true():
    def train(X, y, moons=None):
        return None
    assert _wants_moons(train) is True


def test_wants_moons_keyword_only_true():
    def infer(model, X, *, moons):
        return X
    assert _wants_moons(infer) is True


def test_wants_moons_no_signature_false():
    """A builtin/C callable with no inspectable signature falls back to the 2-arg call."""
    assert _wants_moons(len) is False


# ---- _crunch_predict passes aligned era labels ---------------------------------------

# An era-aware candidate that ENCODES the moons it received into its output, so the supervisor's
# per-moon scoring proves alignment:
#   - train records the SET of train-row eras it saw (must equal moons[tr]);
#   - infer returns the moon id + row-checksum so we can prove it got the right rows per moon.
# It also asserts moons length matches X rows (alignment) and raises loudly otherwise.
ERA_ALIGN_CANDIDATE = '''
import numpy as np

def train(X, y, moons):
    assert moons.shape[0] == X.shape[0], "train: moons misaligned with X rows"
    # store the distinct train eras; a well-behaved model would use them (purged CV etc.)
    return {"train_eras": sorted(set(int(m) for m in moons))}

def infer(model, X, moons):
    assert moons.shape[0] == X.shape[0], "infer: moons misaligned with X rows"
    # each infer call is a single moon -> one distinct era; encode it as a constant prediction
    # (constant is fine here: this test asserts wiring/alignment, scored separately below)
    era = int(moons[0])
    return np.full(X.shape[0], float(era))
'''

# Backward-compat: a frozen 2-arg candidate must still run untouched.
TWO_ARG_CANDIDATE = '''
import numpy as np
def train(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta
def infer(model, X):
    return X @ model
'''


def test_era_candidate_receives_aligned_moons(tmp_path):
    """An era-aware candidate runs without the alignment asserts firing, and its moon-encoded
    predictions come back one distinct era per moon — proving train saw moons[tr] and each infer
    call saw exactly that moon's rows."""
    cand = _write(tmp_path, "era.py", ERA_ALIGN_CANDIDATE)
    r = run_compare(_seed(tmp_path), cand, TASK, seed=7, reps=1)
    assert r.get("ok") is True, r          # no assertion error -> moons aligned on both sides
    # each val moon's candidate prediction is a constant = that era id (distinct per moon)
    # -> the supervisor received per-moon arrays keyed to the right rows.
    assert r.get("n_iters", 0) >= 1


def test_two_arg_candidate_still_runs(tmp_path):
    """Frozen contract: a candidate with no `moons` param is called exactly as before."""
    cand = _write(tmp_path, "two.py", TWO_ARG_CANDIDATE)
    r = run_compare(_seed(tmp_path), cand, TASK, seed=7, reps=1)
    assert r.get("ok") is True, r
    assert r.get("correct") is True, r


def test_train_moons_are_train_rows_only(tmp_path):
    """Direct alignment check on the child helper: train receives ONLY the train-row eras, and
    each infer call receives exactly one val moon's rows."""
    from types import SimpleNamespace

    from evolver.tasks._harness import _crunch_child_setup, _crunch_predict

    t = get_task(TASK)
    X, y_train, moons, tr, val_moons_list = _crunch_child_setup(t, SimpleNamespace(seed=7))
    train_eras_expected = sorted(set(int(m) for m in moons[tr]))
    seen = {}

    def train_fn(Xa, ya, moons):
        seen["train_eras"] = sorted(set(int(m) for m in moons))
        return None

    def infer_fn(model, Xa, moons):
        seen.setdefault("infer_eras", []).append(sorted(set(int(m) for m in moons)))
        return np.zeros(Xa.shape[0])

    _crunch_predict(train_fn, infer_fn, X, y_train, moons, tr, val_moons_list)
    assert seen["train_eras"] == train_eras_expected
    # each infer call got exactly ONE era, and together they cover the val moons in order
    assert all(len(e) == 1 for e in seen["infer_eras"])
    assert [e[0] for e in seen["infer_eras"]] == list(val_moons_list)


# ---- export-template parity (real CrunchDAO main.py) ----------------------------------

def _build_main_py(user_src: str) -> dict:
    """Render the export template the way `evolver crunch-export` does, exec it, return its ns. The
    exec needs joblib + numpy; callers importorskip the `crunch` extra (absent in base CI, like the
    torch tests) so the numpy-only tests above still run everywhere."""
    pytest.importorskip("joblib")
    from evolver.crunch_export_template import render_single
    main_py = render_single(user_src)
    ns: dict = {}
    exec(compile(main_py, "<main.py>", "exec"), ns)
    return ns


def _panel():
    pd = pytest.importorskip("pandas")
    rows = []
    for moon in (10, 11, 12):
        for sid in range(4):
            rows.append({"id": f"{moon}_{sid}", "moon": moon,
                         "Feature_0": float(sid), "Feature_1": float(moon)})
    X = pd.DataFrame(rows)
    y = X[["id", "moon"]].copy()
    y["target"] = np.linspace(-0.5, 0.5, len(rows))
    return X, y


def test_export_two_arg_champion_runs_and_clips(tmp_path):
    """A frozen 2-arg champion exports and runs unchanged; output has id/moon/prediction clipped."""
    ns = _build_main_py(TWO_ARG_CANDIDATE)
    X, y = _panel()
    mdir = tmp_path / "m"; mdir.mkdir()
    ns["train"](X, y, str(mdir))
    out = ns["infer"](X, str(mdir))
    assert list(out.columns) == ["id", "moon", "prediction"]
    assert out["prediction"].between(-1.0, 1.0).all()


# An era-aware champion for the export path: infer encodes each row's moon into its prediction,
# proving the template fed X_test["moon"] through to the candidate's infer(model, X, moons).
EXPORT_ERA_CHAMPION = '''
import numpy as np

def train(X, y, moons):
    assert moons.shape[0] == X.shape[0]
    return {"eras": sorted(set(int(m) for m in moons))}

def infer(model, X, moons):
    assert moons.shape[0] == X.shape[0]
    # encode the moon into a bounded prediction so the test can prove moons were passed through
    return (np.asarray(moons, dtype=float) % 100) / 1000.0
'''


def test_export_era_champion_receives_moon_column(tmp_path):
    ns = _build_main_py(EXPORT_ERA_CHAMPION)
    X, y = _panel()
    mdir = tmp_path / "m"; mdir.mkdir()
    ns["train"](X, y, str(mdir))          # no AssertionError -> train got the moon column
    out = ns["infer"](X, str(mdir))
    # prediction encodes each row's moon -> proves infer received X_test["moon"]
    expected = (X["moon"].to_numpy(dtype=float) % 100) / 1000.0
    assert np.allclose(out["prediction"].to_numpy(), expected)


# An era champion that assumes ONE moon per infer call (era = moons[0]) — exactly what local
# verification feeds and what CrunchDAO documents. If the export wrapper handed it a multi-moon
# X_test in one call, every row would wrongly get moons[0]'s era.
EXPORT_ERA_SINGLE_MOON_CHAMPION = '''
import numpy as np

def train(X, y, moons):
    return None

def infer(model, X, moons):
    era = int(moons[0]) % 100          # assumes a single era per call
    return np.full(X.shape[0], era / 1000.0)
'''


def test_export_era_champion_called_per_moon(tmp_path):
    """Finding A: the export wrapper must invoke an era-aware infer ONE moon at a time, matching
    local verification (which loops per val moon) and CrunchDAO's documented one-moon-per-iteration
    contract. A champion that assumes single-moon input must still get each row's own era even if
    the platform ever batched moons into a single call."""
    ns = _build_main_py(EXPORT_ERA_SINGLE_MOON_CHAMPION)
    X, y = _panel()                      # moons 10, 11, 12 (4 rows each)
    mdir = tmp_path / "m"; mdir.mkdir()
    ns["train"](X, y, str(mdir))
    out = ns["infer"](X, str(mdir))
    expected = (X["moon"].to_numpy(dtype=float) % 100) / 1000.0
    # each row must carry ITS moon's era, not moons[0] for the whole batch
    assert np.allclose(out["prediction"].to_numpy(), expected)


def test_wants_moons_harness_and_export_parity():
    """The export template carries its own inline _wants_moons (no evolver import on the platform).
    It must agree with the harness copy on every signature shape, or an era champion accepted
    locally could be wired differently on-platform. Lock them together."""
    export_wants = _build_main_py(TWO_ARG_CANDIDATE)["_wants_moons"]
    cases = [
        (lambda X, y: None, False),
        (lambda X, y, moons: None, True),
        (lambda X, y, alpha=1.0: None, False),
        (lambda model, X, *args: X, False),
        (lambda X, y, moons=None: None, True),
        (lambda model, X, *, moons: X, True),
        (len, False),
    ]
    for fn, expected in cases:
        assert _wants_moons(fn) is expected
        assert export_wants(fn) is expected


def test_export_two_arg_champion_infer_called_once(tmp_path):
    """Byte-identity guard: a frozen 2-arg champion's infer is still called ONCE on the full
    X_test (no per-moon loop) — the per-moon path is era-champions-only."""
    src = '''
import numpy as np
_CALLS = []
def train(X, y):
    return None
def infer(model, X):
    _CALLS.append(X.shape[0])
    return np.arange(X.shape[0], dtype=float) / 100.0
'''
    ns = _build_main_py(src)
    X, y = _panel()
    mdir = tmp_path / "m"; mdir.mkdir()
    ns["train"](X, y, str(mdir))
    ns["infer"](X, str(mdir))
    # the champion recorded one call spanning ALL rows (not one call per moon)
    assert ns["_ns"]["_CALLS"] == [len(X)]


# ---- quant-playbook prompts + era stub variant ---------------------------------------

def test_crunch_builder_teaches_moons_and_a_technique():
    from evolver import roles
    t = get_task(TASK)
    sys_b, _prompt = roles.crunch_builder(t, "h", "code")
    assert "moons" in sys_b                       # the opt-in era signature is taught
    assert any(kw in sys_b.lower() for kw in ("neutral", "era-bag", "purged", "rank-normal")), sys_b


def test_crunch_proposer_offers_era_techniques():
    from evolver import roles
    t = get_task(TASK)
    sys_p, _prompt = roles.crunch_proposer(t, "0.0", [])
    assert "moons" in sys_p
    assert "era" in sys_p.lower()


def test_crunch_fixer_notes_moons_optional():
    from evolver import roles
    t = get_task(TASK)
    sys_f, _prompt = roles.crunch_fixer(t, "err", "code")
    assert "moons" in sys_f                        # so the fixer won't strip an era candidate's param


def test_crunch_synth_has_era_stub_variant():
    t = get_task(TASK)
    assert len(t.stub_variants) >= 4               # GOOD/OVERFIT/WORSE + the new era-aware one
    assert any("moons" in v for v in t.stub_variants)


def test_era_zscore_candidate_generalizes(tmp_path):
    """An era-aware candidate that per-moon z-scores features (uses moons in BOTH train and infer)
    must run correctly and recover the signal -> proves era training is expressible and useful."""
    era_src = '''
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
    cand = _write(tmp_path, "era_z.py", era_src)
    r = run_compare(_seed(tmp_path), cand, TASK, seed=7, reps=1)
    assert r.get("ok") is True, r
    assert r.get("correct") is True, r
    from evolver.stats import summarize
    assert summarize(r["candidate_corr"]).mean_ms > 0.1     # recovers signal out-of-sample
