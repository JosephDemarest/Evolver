"""LLM-robustness + scoring-correctness fixes (Phase 5)."""
from __future__ import annotations

import numpy as np
import pytest

from evolver.controller import _extract_code
from evolver.roles import auditor, crunch_builder
from evolver.tasks import get_task
from evolver.tasks._harness import _rankdata, _spearman


# 5.1 — pick the real (largest) code block, not a leading pseudo-code snippet
def test_extract_code_picks_largest_block_not_first():
    text = ("Idea:\n```python\n# pseudo\n```\n"
            "Solution:\n```python\nimport numpy as np\n\n\ndef run(X):\n    return np.asarray(X)\n```\n")
    code = _extract_code(text)
    assert "def run(X)" in code and "pseudo" not in code


# 5.4 — Spearman uses AVERAGE ranks for ties (matches scipy)
def test_rankdata_average_ranks_for_ties():
    assert list(_rankdata(np.array([1.0, 2.0, 2.0, 4.0]))) == [0.0, 1.5, 1.5, 3.0]


def test_spearman_matches_scipy_on_ties():
    # ordinal ranks wrongly returned 1.0 here; average ranks give scipy's 0.9486832980505138.
    assert _spearman([1, 2, 2, 4], [1, 2, 3, 4]) == pytest.approx(0.9486832980505138, abs=1e-9)


# 5.2 — auditor keeps head AND tail (a bottom-of-file reward-hack stays visible)
def test_auditor_keeps_head_and_tail():
    code = "A" * 7000 + "SNEAKY_OVERRIDE_AT_BOTTOM"
    _system, prompt = auditor(get_task("example_vecops"), code)
    assert "SNEAKY_OVERRIDE_AT_BOTTOM" in prompt   # tail survived middle-truncation
    assert "truncated" in prompt


# 5.3 — concrete early-stopping value, not a literal `n`
def test_crunch_builder_uses_concrete_early_stopping():
    system, _prompt = crunch_builder(get_task("example_vecops"), "h", "code")
    assert "lightgbm.early_stopping(50)" in system
    assert "early_stopping(n)" not in system
