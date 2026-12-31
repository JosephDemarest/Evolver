"""Top-K archive + ensemble export (Tier 2, Branch 2).

Why: the swarm accumulates many accepted candidates (each passed the two-tier held-out verifier).
Rank-averaging the top-K is a near-free correlation boost for a rank-correlation metric and cuts
week-to-week variance. `store.top_candidates` selects them; `crunch-export --ensemble N` wraps them
into a CrunchDAO main.py that rank-averages per moon. The single-champion path stays byte-identical.
No upload — export only writes the local main.py.
"""
import numpy as np
import pytest
from typer.testing import CliRunner

from evolver.cli import app
from evolver.controller import Evolver

TASK = "crunch_synth"
runner = CliRunner()


def _accept(ev, gen, value, code):
    """Insert an accepted+verified+valid crunch candidate with a primary corr `value`."""
    cid = ev.store.add_candidate(TASK, parent_id=None, generation=gen, code_path="",
                                 status="accepted")
    ev.store.conn.execute("UPDATE candidates SET code=? WHERE id=?", (code, cid))
    ev.store.add_score(cid, "spearman", value, is_primary=True, higher_better=True,
                       validity="valid", verified=True)
    return cid


def _reject(ev, gen, value, code):
    cid = ev.store.add_candidate(TASK, parent_id=None, generation=gen, code_path="",
                                 status="rejected")
    ev.store.conn.execute("UPDATE candidates SET code=? WHERE id=?", (code, cid))
    ev.store.add_score(cid, "spearman", value, is_primary=True, higher_better=True,
                       validity="invalid", verified=False)
    return cid


# ---- store.top_candidates -----------------------------------------------------------

def test_top_candidates_best_first_with_code(tmp_path):
    ev = Evolver(tmp_path, task_id=TASK)
    ev.init_project()
    _accept(ev, 1, 0.02, "A")
    _accept(ev, 2, 0.05, "B")     # best
    _accept(ev, 3, 0.03, "C")
    rows = ev.store.top_candidates(TASK, 2)
    assert [r["code"] for r in rows] == ["B", "C"]      # highest corr first (higher_better)
    assert rows[0]["value"] == 0.05
    ev.close()


def test_top_candidates_excludes_rejected_and_unverified(tmp_path):
    ev = Evolver(tmp_path, task_id=TASK)
    ev.init_project()
    _accept(ev, 1, 0.02, "ok")
    _reject(ev, 2, 0.99, "rejected-high-value")          # not accepted -> excluded
    rows = ev.store.top_candidates(TASK, 5)
    assert [r["code"] for r in rows] == ["ok"]
    ev.close()


def test_top_candidates_caps_and_underflows(tmp_path):
    ev = Evolver(tmp_path, task_id=TASK)
    ev.init_project()
    _accept(ev, 1, 0.02, "A")
    _accept(ev, 2, 0.05, "B")
    assert len(ev.store.top_candidates(TASK, 1)) == 1    # cap
    assert len(ev.store.top_candidates(TASK, 9)) == 2    # fewer than asked -> what exists
    ev.close()


# ---- ensemble template (rank-average per moon) --------------------------------------

_MODEL_POS = '''
import numpy as np
def train(X, y):
    return None
def infer(model, X):
    return X[:, 0].astype(float)          # rank ascending by Feature_0
'''
_MODEL_NEG = '''
import numpy as np
def train(X, y):
    return None
def infer(model, X):
    return -X[:, 0].astype(float)         # rank descending by Feature_0 (opposite of _MODEL_POS)
'''
_MODEL_ERA = '''
import numpy as np
def train(X, y, moons):
    return None
def infer(model, X, moons):
    return X[:, 0].astype(float) + 0.0 * moons[0]   # uses moons; ranks by Feature_0
'''
_MODEL_NAN = '''
import numpy as np
def train(X, y):
    return None
def infer(model, X):
    return np.full(X.shape[0], np.nan)    # junk -> must be neutralized, not corrupt the ensemble
'''


def _build_ensemble_main_py(sources: list[str]) -> dict:
    pytest.importorskip("joblib")
    from evolver.crunch_export_template import render_ensemble
    main_py = render_ensemble(sources)
    ns: dict = {}
    exec(compile(main_py, "<ensemble_main.py>", "exec"), ns)
    return ns


def _panel(moons=(10, 11)):
    pd = pytest.importorskip("pandas")
    rows = []
    for moon in moons:
        for sid in range(5):
            rows.append({"id": f"{moon}_{sid}", "moon": moon,
                         "Feature_0": float(sid), "Feature_1": float(moon)})
    X = pd.DataFrame(rows)
    y = X[["id", "moon"]].copy()
    y["target"] = np.linspace(-0.5, 0.5, len(rows))
    return X, y


def test_ensemble_rank_averages_opposite_models(tmp_path):
    """Two models with OPPOSITE orderings rank-average to the mid-rank -> a (near-)constant
    ensemble prediction within each moon. Proves per-moon rank-averaging."""
    ns = _build_ensemble_main_py([_MODEL_POS, _MODEL_NEG])
    X, y = _panel()
    mdir = tmp_path / "m"; mdir.mkdir()
    ns["train"](X, y, str(mdir))
    out = ns["infer"](X, str(mdir))
    for m in (10, 11):
        vals = out.loc[out["moon"] == m, "prediction"].to_numpy()
        assert np.allclose(vals, vals[0])              # opposite ranks cancel -> constant
    assert out["prediction"].between(-1.0, 1.0).all()


def test_ensemble_mixes_era_and_plain_models(tmp_path):
    """An era-aware model (train/infer with moons) and a plain 2-arg model ensemble together."""
    ns = _build_ensemble_main_py([_MODEL_POS, _MODEL_ERA])
    X, y = _panel()
    mdir = tmp_path / "m"; mdir.mkdir()
    ns["train"](X, y, str(mdir))
    out = ns["infer"](X, str(mdir))
    # both rank ascending by Feature_0 -> agree -> ensemble ranks ascending by Feature_0 per moon
    for m in (10, 11):
        sub = out[out["moon"] == m].sort_values("prediction")
        assert list(sub["id"].str.split("_").str[1].astype(int)) == [0, 1, 2, 3, 4]


def test_ensemble_neutralizes_nonfinite_model(tmp_path):
    """A model emitting NaN contributes a neutral 0.5 and never corrupts the ensemble output."""
    ns = _build_ensemble_main_py([_MODEL_POS, _MODEL_NAN])
    X, y = _panel()
    mdir = tmp_path / "m"; mdir.mkdir()
    ns["train"](X, y, str(mdir))
    out = ns["infer"](X, str(mdir))
    assert np.all(np.isfinite(out["prediction"].to_numpy()))    # NaN model didn't poison output
    # the finite model still drives the ordering within each moon
    for m in (10, 11):
        sub = out[out["moon"] == m].sort_values("prediction")
        assert list(sub["id"].str.split("_").str[1].astype(int)) == [0, 1, 2, 3, 4]


# ---- crunch-export --ensemble CLI wiring --------------------------------------------

def _project_with_accepts(tmp_path, sources_by_value):
    ev = Evolver(tmp_path, task_id=TASK)
    ev.init_project()
    for i, (val, code) in enumerate(sources_by_value, start=1):
        _accept(ev, i, val, code)
    ev.close()


def test_export_ensemble_writes_multi_model_main(tmp_path):
    pytest.importorskip("joblib")
    _project_with_accepts(tmp_path, [(0.03, _MODEL_POS), (0.05, _MODEL_ERA)])
    ws = tmp_path / "ws"; ws.mkdir()
    r = runner.invoke(app, ["crunch-export", "--to", str(ws), "--project", str(tmp_path),
                            "--task", TASK, "--ensemble", "2"])
    assert r.exit_code == 0, r.output
    main_py = (ws / "main.py").read_text(encoding="utf-8")
    assert "_USER_SRCS" in main_py                     # the ensemble template, not the single one
    # exec it end-to-end on a small panel -> trains 2, infers valid [0,1]
    ns: dict = {}
    exec(compile(main_py, "<m>", "exec"), ns)
    X, y = _panel()
    mdir = tmp_path / "md"; mdir.mkdir()
    ns["train"](X, y, str(mdir))
    out = ns["infer"](X, str(mdir))
    assert out["prediction"].between(-1.0, 1.0).all()


def test_export_single_champion_is_byte_identical(tmp_path):
    """Omitting --ensemble (or =1) keeps the exact single-champion template output."""
    from evolver.crunch_export_template import render_single
    Evolver(tmp_path, task_id=TASK).init_project()
    sol = tmp_path / "sol.py"; sol.write_text(_MODEL_POS, encoding="utf-8")
    ws = tmp_path / "ws"; ws.mkdir()
    r = runner.invoke(app, ["crunch-export", "--to", str(ws), "--project", str(tmp_path),
                            "--task", TASK, "--solution", str(sol)])
    assert r.exit_code == 0, r.output
    expected = render_single(_MODEL_POS)
    assert (ws / "main.py").read_text(encoding="utf-8") == expected


def test_export_ensemble_blocks_offlist_member(tmp_path):
    """A top-K member importing an unlisted lib blocks the whole ensemble unless --allow-unlisted."""
    off = "import pytest\n" + _MODEL_POS
    _project_with_accepts(tmp_path, [(0.05, off), (0.03, _MODEL_ERA)])
    ws = tmp_path / "ws"; ws.mkdir()
    r = runner.invoke(app, ["crunch-export", "--to", str(ws), "--project", str(tmp_path),
                            "--task", TASK, "--ensemble", "2"])
    assert r.exit_code == 1, r.output
    assert "whitelist" in r.output.lower()
    assert not (ws / "main.py").exists()
    r2 = runner.invoke(app, ["crunch-export", "--to", str(ws), "--project", str(tmp_path),
                             "--task", TASK, "--ensemble", "2", "--allow-unlisted"])
    assert r2.exit_code == 0, r2.output
    assert (ws / "main.py").exists()
