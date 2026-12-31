"""host_status telemetry + the `evolver fleet` view: per-worker rows, upsert, best-effort safety."""
from __future__ import annotations

from evolver.store import Store


def test_register_heartbeat_and_list(tmp_path):
    st = Store(tmp_path / "e.db")
    st.init_schema()
    st.register_host("hostA-1", "hostA", 16, 64.0, "subprocess", 111)
    st.register_host("hostA-2", "hostA", 16, 64.0, "subprocess", 222)
    st.heartbeat_host("hostA-1", 5)
    rows = st.list_host_status()
    assert {r["owner"] for r in rows} == {"hostA-1", "hostA-2"}
    a1 = next(r for r in rows if r["owner"] == "hostA-1")
    assert a1["host"] == "hostA" and a1["cores"] == 16 and a1["completed"] == 5
    st.close()


def test_register_host_upserts(tmp_path):
    st = Store(tmp_path / "e.db")
    st.init_schema()
    st.register_host("w", "h", 8, 32.0, "subprocess", 1)
    st.register_host("w", "h", 8, 32.0, "subprocess", 1)   # same owner -> upsert, no duplicate row
    assert len(st.list_host_status()) == 1
    st.close()


def test_telemetry_is_best_effort_without_table(tmp_path):
    """A DB without host_status (unmigrated) must no-op, never raise — telemetry can't break a worker."""
    st = Store(tmp_path / "e.db")           # no init_schema -> table absent
    st.register_host("w", "h", 1, 1.0, "x", 1)
    st.heartbeat_host("w", 1)
    assert st.list_host_status() == []
    st.close()


def test_render_fleet_runs(tmp_path):
    from evolver.cli import _render_fleet
    st = Store(tmp_path / "e.db")
    st.init_schema()
    st.register_host("hostA-1", "hostA", 16, 64.0, "subprocess", 111)
    _render_fleet(st)                        # exercises the aggregation + table render; must not raise
    st.close()
