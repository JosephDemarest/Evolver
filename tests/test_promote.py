"""Promotion must never regress the exported champion: a mediocre sibling that acquires the
promote lock last must not overwrite the true DB best in workspace/target/solution.py."""
from __future__ import annotations

import subprocess
from pathlib import Path

from evolver.controller import Evolver


def test_promote_skips_when_not_global_best(tmp_path):
    ev = Evolver(str(tmp_path), "example_vecops")
    ev.init_project()
    task = ev.task

    a = ev.store.add_candidate(task.task_id, None, 1, "", hypothesis="A", builder_backend="x")
    b = ev.store.add_candidate(task.task_id, None, 1, "", hypothesis="B", builder_backend="x")
    a_code = ev._write_candidate_code(a, "# candidate A (mediocre)\n")
    ev._write_candidate_code(b, "# candidate B (champion)\n")

    # lower latency is better (higher_better=False): B (1.0 ms) beats A (5.0 ms) and the seed.
    for cid, val in [(a, 5.0), (b, 1.0)]:
        ev.store.set_candidate_status(cid, "accepted")
        ev.store.add_score(cid, task.primary_metric, val, unit="ms", is_primary=True,
                           higher_better=False, correctness_ok=True, significant=True,
                           validity="valid", verified=True)
    assert ev.store.best_candidate(task.task_id)["id"] == b

    target = ev.workspace / "solution.py"
    before = target.read_text(encoding="utf-8")              # the gen-0 seed currently exported
    assert ev._promote(a, a_code, "mediocre", None) is None  # A is not the best -> skip the copy
    assert target.read_text(encoding="utf-8") == before      # exported champion left untouched
    ev.close()


def _git(cwd, *args) -> str:
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                          cwd=cwd, check=True, capture_output=True, text=True).stdout


def _accept_better(ev) -> tuple[int, Path]:
    cid = ev.store.add_candidate(ev.task.task_id, None, 1, "", builder_backend="x", status="accepted")
    ev.store.add_score(cid, ev.task.primary_metric, 0.0001, unit="ms", is_primary=True,
                       correctness_ok=True, significant=True, validity="valid", verified=True)
    return cid, ev._write_candidate_code(cid, "# champion\n")


def test_promote_commits_only_the_champion(tmp_path, monkeypatch):
    """Whatever the user has staged must stay staged, not land in an automated commit."""
    for k, v in {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
                 "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com"}.items():
        monkeypatch.setenv(k, v)
    _git(tmp_path, "init", "-q")
    with Evolver(tmp_path) as ev:
        ev.init_project()
        (tmp_path / "wip.txt").write_text("mine", encoding="utf-8")
        _git(tmp_path, "add", "wip.txt")
        cid, code = _accept_better(ev)
        assert ev._promote(cid, code, "2x")
    assert _git(tmp_path, "show", "--name-only", "--format=", "HEAD").split() == \
        ["workspace/target/solution.py"]
    assert _git(tmp_path, "diff", "--cached", "--name-only").split() == ["wip.txt"]


def test_promote_leaves_an_enclosing_repository_alone(tmp_path):
    """A project directory inside someone's repository must not add commits to it."""
    _git(tmp_path, "init", "-q")
    proj = tmp_path / "proj"
    proj.mkdir()
    with Evolver(proj) as ev:
        ev.init_project()
        cid, code = _accept_better(ev)
        assert ev._promote(cid, code, "2x") is None
        assert (ev.workspace / "solution.py").read_text(encoding="utf-8") == "# champion\n"
    assert _git(tmp_path, "rev-list", "--all", "--count").strip() == "0"
