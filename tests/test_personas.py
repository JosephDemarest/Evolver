"""Personas (division of labor) and the shared playbook of proven wins."""
import json

from evolver import roles
from evolver.backends.base import AgentSpec
from evolver.controller import Evolver, _win_lines
from evolver.personas import persona_ids, persona_text
from evolver.tasks import get_task


def test_persona_text_known_and_unknown():
    assert "AGGRESSIVE" in persona_text("aggressive")
    assert persona_text(None) == ""
    assert persona_text("nope") == ""
    assert "aggressive" in persona_ids()


def test_proposer_injects_persona_and_wins():
    task = get_task("example_vecops")
    sys, prompt = roles.proposer(task, "1.0 ms", ["old idea"],
                                 persona=persona_text("aggressive"),
                                 wins=["fused mean/std (1.4x)"])
    assert sys.startswith("You are an AGGRESSIVE")
    assert "PROVEN WINS" in prompt
    assert "fused mean/std (1.4x)" in prompt


def test_proposer_without_persona_or_wins_is_clean():
    task = get_task("example_vecops")
    sys, prompt = roles.proposer(task, "1.0 ms", [])
    assert sys.startswith("You are a performance engineer")
    assert "PROVEN WINS" not in prompt


def test_win_lines_renders_speedup_and_filters_seed():
    rows = [{"hypothesis": "vectorize", "detail_json": json.dumps({"tier1": {"speedup": 3.2}})},
            {"hypothesis": "seed", "detail_json": "{}"}]
    assert _win_lines(rows) == ["vectorize (3.20x)"]


def test_swarm_run_records_persona(tmp_path):
    ev = Evolver(tmp_path)
    ev.init_project()
    res = ev.run_once(spec=AgentSpec(name="k1", persona="kernel_specialist",
                                     default_backend="stub"))
    assert res.status == "accepted", res.reason
    cand = ev.store.get_candidate(res.candidate_id)
    assert cand["persona"] == "kernel_specialist"
    ev.close()


def test_playbook_accumulates_accepted_wins(tmp_path):
    ev = Evolver(tmp_path)
    ev.init_project()
    res = ev.run_once(forced_backend="stub")          # gen 1 → accepted FAST variant
    assert res.status == "accepted", res.reason
    wins = ev.store.playbook("example_vecops")
    assert wins                                        # the win is in the playbook
    assert any((w["hypothesis"] or "") not in ("", "seed") for w in wins)
    ev.close()
