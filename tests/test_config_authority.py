"""seed_config reconciles evolver.toml with the DB.

STATIC globals (compute_cap, diversity_window) follow the file, so the pool (which reads the TOML
cfg) and the lease boundary (which reads config_kv in the DB) never diverge. RUNTIME-owned globals
that an operator changes live via the CLI (kill_switch, global_cap_usd, active_backend_lock) are
seeded once and then owned by the DB, so a worker re-boot's re-seed can't silently revert them."""
from __future__ import annotations

from evolver.store import Store


def _store(tmp_path) -> Store:
    st = Store(tmp_path / "evolver.db")
    st.init_schema()
    return st


def test_seed_config_repropagates_static_globals_from_toml(tmp_path):
    """Editing a static global in evolver.toml and re-seeding (every worker boot re-seeds) must
    update the DB. Otherwise the pool (which reads the file) and the lease (which reads the DB)
    would enforce different caps."""
    st = _store(tmp_path)
    st.seed_config({"compute_cap": 1, "diversity_window": 10}, {})
    assert st.get_config("compute_cap") == "1"

    # operator edits evolver.toml; the next boot re-seeds from the new file
    st.seed_config({"compute_cap": 3, "diversity_window": 25}, {})
    assert int(st.get_config("compute_cap")) == 3, "TOML edit to a static cap must reach the DB"
    assert int(st.get_config("diversity_window")) == 25


def test_seed_config_preserves_runtime_owned_globals(tmp_path):
    """A live operator override must survive a worker re-boot: re-seeding must NOT reset the
    runtime-mutable globals to their TOML values, or a booting worker could silently switch the
    kill switch off or raise a throttled spend cap."""
    st = _store(tmp_path)
    st.seed_config({"kill_switch": "off", "global_cap_usd": 2.0, "active_backend_lock": ""}, {})
    st.set_config("kill_switch", "on")          # operator trips the kill switch live
    st.set_config("global_cap_usd", 0.5)        # operator throttles spend live
    st.set_config("active_backend_lock", "stub")

    st.seed_config({"kill_switch": "off", "global_cap_usd": 2.0, "active_backend_lock": ""}, {})
    assert st.get_config("kill_switch") == "on", "re-seed must not reset the live kill switch"
    assert float(st.get_config("global_cap_usd")) == 0.5, "re-seed must not raise a throttled cap"
    assert st.get_config("active_backend_lock") == "stub"
