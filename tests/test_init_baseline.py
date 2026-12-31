"""init_project must reject a baseline that doesn't run or isn't correct, instead of seeding a
fake 'accepted, verified' gen-0 champion (which would make every later candidate look worse)."""
from __future__ import annotations

import dataclasses

import pytest

from evolver.controller import Evolver

BROKEN = "def run(X):\n    raise RuntimeError('seed is broken')\n"


def test_init_rejects_broken_baseline(tmp_path):
    ev = Evolver(str(tmp_path), "example_vecops")
    ev.task = dataclasses.replace(ev.task, seed_solution=BROKEN)
    with pytest.raises(RuntimeError):
        ev.init_project()
    assert ev.store.candidate_count("example_vecops") == 0    # no phantom accepted seed
    ev.close()


def test_init_seeds_valid_baseline(tmp_path):
    ev = Evolver(str(tmp_path), "example_vecops")
    ev.init_project()
    assert ev.store.candidate_count("example_vecops") == 1
    assert ev.store.best_candidate("example_vecops") is not None   # a real, measured champion
    ev.close()
