"""`--project <new folder>` is the README's first command, so it must not need a mkdir first."""
from __future__ import annotations

import pytest
from typer.testing import CliRunner

from evolver.cli import app

run = CliRunner().invoke


def test_init_creates_the_project_directory(tmp_path):
    proj = tmp_path / "new" / "demo"
    res = run(app, ["init", "--project", str(proj)])
    assert res.exit_code == 0, res.output
    assert (proj / "evolver.db").is_file()
    assert "--backend stub --project" in " ".join(res.output.split())   # the hint has to work as printed


@pytest.mark.parametrize("args", [["run", "--backend", "stub"], ["status"], ["doctor"], ["kill"]])
def test_other_commands_explain_a_missing_directory(tmp_path, args):
    proj = tmp_path / "missing"
    res = run(app, [*args, "--project", str(proj)])
    assert res.exit_code == 1
    assert "No such project directory" in res.output
    assert not proj.exists()
