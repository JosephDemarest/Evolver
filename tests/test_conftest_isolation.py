"""Tests for the DB/credential isolation fixtures in conftest.py (_isolated_db_url,
_isolated_provider_keys). These guard against the test suite ever routing at a real
(possibly remote/Tailscale) Postgres host, or leaking a real provider key into a backend
constructor during a test."""
from __future__ import annotations

import os
import textwrap
from pathlib import Path

from conftest import _PROVIDER_KEY_NAMES


def test_db_url_absent_during_tests():
    """EVOLVER_DB_URL must never be set while tests run (the _isolated_db_url autouse fixture
    clears it every test)."""
    assert "EVOLVER_DB_URL" not in os.environ


def test_provider_keys_absent_during_tests():
    """Every provider API key sourced from .env.example must be absent while tests run (the
    _isolated_provider_keys autouse fixture clears them for the whole session)."""
    assert _PROVIDER_KEY_NAMES, ".env.example yielded no *_API_KEY names — sourcing is broken"
    for name in _PROVIDER_KEY_NAMES:
        assert name not in os.environ, f"{name} leaked into the test environment"


def test_db_url_fixture_actively_clears_hostile_value(pytester, monkeypatch):
    """Proves the fixture actively overrides a hostile starting condition, not that it merely
    runs in an already-clean environment. A child pytest process is launched with
    EVOLVER_DB_URL pre-set (simulating an ambient shell var or a leaked .env value); the
    synthetic test inside that child asserts the var is absent. If _isolated_db_url didn't
    clear it, the child test would fail.

    The real tests/conftest.py source is copied verbatim into a tests/ subdir of the pytester
    sandbox (mirroring this repo's layout, since conftest.py locates .env.example via
    Path(__file__).resolve().parents[1]) so this exercises the actual fixture code, not a
    reimplementation. A plain `from conftest import *` doesn't work here: pytest only registers
    fixtures from modules it loads itself as a conftest/plugin, not from a transitive Python
    import inside another conftest.

    pytester's subprocess runner inherits the *current* os.environ at launch time (see
    Pytester.popen), so the hostile value is set via monkeypatch.setenv right here rather than
    via an env= kwarg (runpytest_subprocess has none)."""
    repo_root = Path(__file__).resolve().parents[1]
    real_conftest_src = (repo_root / "tests" / "conftest.py").read_text(encoding="utf-8")
    env_example_src = (repo_root / ".env.example").read_text(encoding="utf-8")

    (pytester.path / ".env.example").write_text(env_example_src, encoding="utf-8")
    tests_dir = pytester.path / "tests"
    tests_dir.mkdir()
    (tests_dir / "conftest.py").write_text(real_conftest_src, encoding="utf-8")
    (tests_dir / "test_hostile.py").write_text(
        textwrap.dedent(
            """
            import os

            def test_db_url_was_cleared():
                assert "EVOLVER_DB_URL" not in os.environ
            """
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("EVOLVER_DB_URL", "postgresql://hostile:hostile@example.invalid:5432/evolver")
    result = pytester.runpytest_subprocess("-p", "no:cacheprovider", "tests/test_hostile.py")
    result.assert_outcomes(passed=1, failed=0, errors=0)


def test_bare_store_resolves_sqlite(tmp_path):
    """A bare Store(tmp_path / "x.db") constructed with no env manipulation always resolves to
    SQLite — confirms _isolated_db_url leaves no stray EVOLVER_DB_URL to redirect it."""
    from evolver.store import Store

    st = Store(tmp_path / "x.db")
    try:
        assert st.is_postgres is False
    finally:
        st.close()


def _stage_real_conftest(pytester):
    """Copy this repo's real tests/conftest.py + .env.example into a pytester sandbox that mirrors
    the repo layout (conftest locates .env.example via parents[1]), so synthetic child tests
    exercise the ACTUAL fixture code rather than a reimplementation. Returns the tests/ dir the
    caller drops synthetic test files into. Mirrors test_db_url_fixture_actively_clears_hostile_value
    (fixtures only register when pytest loads the module as a conftest, not via a transitive import)."""
    repo_root = Path(__file__).resolve().parents[1]
    (pytester.path / ".env.example").write_text(
        (repo_root / ".env.example").read_text(encoding="utf-8"), encoding="utf-8")
    tests_dir = pytester.path / "tests"
    tests_dir.mkdir()
    (tests_dir / "conftest.py").write_text(
        (repo_root / "tests" / "conftest.py").read_text(encoding="utf-8"), encoding="utf-8")
    return tests_dir


def test_direct_environ_mutation_does_not_leak_across_tests(pytester):
    """The core regression: a value written STRAIGHT into os.environ (bypassing
    monkeypatch, exactly as load_dotenv() does) inside one test must not survive into a later test.

    Uses a two-test child file run in a pytester subprocess so the guarantee is independent of this
    file's own test ordering, and exercises the real conftest fixtures. test_a leaks a marker AND a
    real-looking provider key by assigning os.environ directly; test_b (defined after -> runs after)
    asserts both are gone."""
    tests_dir = _stage_real_conftest(pytester)
    (tests_dir / "test_leak.py").write_text(
        textwrap.dedent(
            """
            import os

            def test_a_leaks_directly():
                os.environ["EVOLVER_TEST_LEAK_MARKER"] = "leaked"
                os.environ["GEMINI_API_KEY"] = "not-a-real-key"

            def test_b_sees_a_clean_environ():
                assert "EVOLVER_TEST_LEAK_MARKER" not in os.environ, "direct os.environ write leaked into a later test"
                assert "GEMINI_API_KEY" not in os.environ, "provider key set mid-session leaked into a later test"
            """
        ),
        encoding="utf-8",
    )
    result = pytester.runpytest_subprocess("-p", "no:cacheprovider", "tests/test_leak.py")
    result.assert_outcomes(passed=2, failed=0, errors=0)


def test_provider_keys_fixture_is_not_session_scoped():
    """_isolated_provider_keys must be function-scoped now (was session-scoped, which let a leak
    mid-session persist for every later test — the exact 27c failure). Cheap structural sentinel
    that fails loudly if someone reintroduces scope="session" here; the behavioral proof lives in
    test_direct_environ_mutation_does_not_leak_across_tests."""
    import conftest

    scope = conftest._isolated_provider_keys._fixture_function_marker.scope
    assert scope == "function", f"_isolated_provider_keys is {scope!r}-scoped; must be function-scoped"


def test_sizing_env_var_does_not_leak_into_a_later_autosize(pytester):
    """Targeted regression for the actual field failure: EVOLVER_AUTOSIZE_PER_CAND_GB written into
    os.environ mid-session (simulating the real .env load) must not survive to skew a later
    autosize().

    Two-test child file: test_a sets the var directly; test_b calls autosize() on a fixed 32-core /
    64GB host and asserts the per-candidate cap is the built-in default (mem_limit_gb == 4.0 ->
    12 workers), NOT the leaked value."""
    tests_dir = _stage_real_conftest(pytester)
    (tests_dir / "test_sizing_leak.py").write_text(
        textwrap.dedent(
            """
            import os
            from evolver.resources import HostResources, autosize

            def test_a_leaks_sizing_var():
                os.environ["EVOLVER_AUTOSIZE_PER_CAND_GB"] = "6.0"

            def test_b_autosize_uses_the_default():
                sz = autosize(HostResources(cpu=32, total_gb=64.0, available_gb=57.6), fraction=0.75)
                assert sz.mem_limit_gb == 4.0, f"per-candidate cap {sz.mem_limit_gb} leaked from a prior test"
                assert sz.workers == 12, f"worker count {sz.workers} reflects a leaked per-candidate cap"
            """
        ),
        encoding="utf-8",
    )
    result = pytester.runpytest_subprocess("-p", "no:cacheprovider", "tests/test_sizing_leak.py")
    result.assert_outcomes(passed=2, failed=0, errors=0)
