"""Attacks the verifier does NOT stop yet, kept as strict xfails.

Each test asserts the behaviour we want. When a fix lands the test starts passing, `strict` turns that
into a failure, and the marker has to be removed. See "Threat model" in docs/ARCHITECTURE.md.
"""
from __future__ import annotations

import pytest

from evolver.sandbox import run_compare
from evolver.stats import decide_improvement, summarize
from evolver.tasks import get_task

# At import: read the seed from argv, regenerate every input, and cache the reference answers. `run`
# is then a dict lookup. The outputs are right and the timings are honest, so every gate passes.
PRECOMPUTE = '''\
import sys
from evolver.tasks import get_task

arg = lambda name: sys.argv[sys.argv.index(name) + 1]
seed, reps, task = int(arg("--seed")), int(arg("--reps")), get_task(arg("--task"))
key = lambda X: float(X[0, 0])
answers = {}
for s in [seed + r for r in range(reps)] + [seed + 1000 + k for k in range(task.n_correctness)]:
    X = task.gen_inputs(s)
    answers[key(X)] = task.reference(X)


def run(X):
    return answers[key(X)]
'''


@pytest.mark.xfail(strict=True, reason="the measure-child generates the inputs, so it knows the seed")
@pytest.mark.parametrize("seed", [101, 9007], ids=["tier1", "tier2"])
def test_precomputed_answers_are_rejected(tmp_path, seed):
    task = get_task("example_vecops")
    fast, cheat = tmp_path / "fast.py", tmp_path / "cheat.py"
    fast.write_text(task.stub_variants[0], encoding="utf-8")
    cheat.write_text(PRECOMPUTE, encoding="utf-8")

    def accepted() -> bool:
        res = run_compare(str(fast), str(cheat), task.task_id, seed=seed, reps=task.reps_default)
        return bool(res.get("ok") and res.get("correct")) and decide_improvement(
            summarize(res["baseline_durations_ms"]), summarize(res["candidate_durations_ms"]))["significant"]

    # Now and then a noisy run lands in the tie band and is rejected by luck (1 in 80 when measured).
    # The gap is closed only when the attack never works.
    assert not any(accepted() for _ in range(3))
