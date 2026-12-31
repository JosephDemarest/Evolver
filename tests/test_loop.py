"""End-to-end smoke test: the offline loop accepts a real speedup at zero cost."""
from evolver.controller import Evolver


def test_offline_generation_cycle(tmp_path):
    ev = Evolver(tmp_path)
    ev.init_project()
    seed_best = ev.store.best_candidate("example_vecops")["primary_value"]

    g1 = ev.run_once(forced_backend="stub")
    assert g1.status == "accepted", g1.reason
    assert g1.speedup and g1.speedup > 2.0

    champ = ev.store.best_candidate("example_vecops")["primary_value"]
    assert champ < seed_best                        # champion got faster

    g2 = ev.run_once(forced_backend="stub")         # slower variant
    assert g2.status == "rejected"

    g3 = ev.run_once(forced_backend="stub")         # incorrect variant
    assert g3.status == "rejected"

    assert ev.store.total_spent_usd() == 0.0        # stub never spends
    ev.close()


def test_kill_switch_blocks(tmp_path):
    ev = Evolver(tmp_path)
    ev.init_project()
    ev.store.set_config("kill_switch", "on")
    res = ev.run_once(forced_backend="stub")
    assert res.status == "blocked"
    ev.close()
