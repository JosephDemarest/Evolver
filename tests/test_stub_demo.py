"""The offline demo is the first thing a new user runs, so its text has to describe what happened."""
from __future__ import annotations

import json

import pytest

from evolver.controller import _stub_hypothesis
from evolver.stats import decide_gain, summarize
from evolver.tasks import all_tasks, get_task

STUB_TASKS = sorted(t.task_id for t in all_tasks().values() if t.stub_variants)


@pytest.mark.parametrize("task_id", STUB_TASKS)
def test_every_canned_variant_has_its_own_hypothesis(task_id):
    task = get_task(task_id)
    assert len(task.stub_hypotheses) == len(task.stub_variants)
    assert len(set(task.stub_hypotheses)) == len(task.stub_hypotheses)


def test_hypothesis_tracks_the_variant_the_builder_returns():
    task = get_task("kernel_gelu")
    n = len(task.stub_variants)
    texts = [json.loads(_stub_hypothesis(task, i)["stub_hypothesis"])["hypothesis"] for i in range(n + 1)]
    assert texts == [*task.stub_hypotheses, task.stub_hypotheses[0]]


def test_a_correlation_loss_is_printed_with_one_sign():
    d = decide_gain(summarize([0.5, 0.6, 0.55]), summarize([0.1, 0.2, 0.1]))
    assert not d["significant"]
    assert "(-0.4167," in d["reason"] and "+-" not in d["reason"]
