"""`backend enable` must create the rate bucket so a LATE-enabled backend is actually limited.

seed_config builds rate buckets only at init time. A backend added to evolver.toml afterwards (with
tpm/rpm) and turned on with `evolver backend enable <name>` used to get a backend_state row but NO
rate bucket -- so its tpm/rpm went unenforced. The fix calls store.ensure_rate_bucket on enable."""
from __future__ import annotations

from typer.testing import CliRunner

from evolver.cli import app
from evolver.store import Store

runner = CliRunner()

_TOML = """
[backends.ratelimited]
enabled = false
kind = "stub"
tpm = 1000
rpm = 30
"""


def _init(tmp_path):
    res = runner.invoke(app, ["init", "--project", str(tmp_path), "--task", "example_vecops"])
    assert res.exit_code == 0, res.output


def test_enable_creates_rate_bucket(tmp_path):
    _init(tmp_path)

    # The backend is introduced into the project config AFTER init (the real scenario), so init's
    # seed_config never made its bucket.
    (tmp_path / "evolver.toml").write_text(_TOML, encoding="utf-8")

    st = Store(tmp_path / "evolver.db")
    assert st.rate_bucket("ratelimited") is None, "precondition: no bucket before enable"
    st.close()

    res = runner.invoke(app, ["backend", "enable", "ratelimited", "--project", str(tmp_path)])
    assert res.exit_code == 0, res.output

    st = Store(tmp_path / "evolver.db")
    try:
        rb = st.rate_bucket("ratelimited")
        assert rb is not None, "enable must create the rate bucket for a tpm/rpm backend"
        assert rb["tpm"] == 1000
        assert rb["rpm"] == 30
        row = st.backend_row("ratelimited")
        assert row is not None and row["enabled"], "backend should also be enabled"
    finally:
        st.close()


_CAPPED_TOML = """
[backends.latecap]
enabled = false
kind = "stub"
cap_usd = 1.25
cap_jobs = 7
tpm = 1000
rpm = 30
"""


def test_enable_preserves_configured_caps(tmp_path):
    """A backend whose caps are set in config BEFORE it is enabled must keep those caps after a
    late `backend enable` -- the CLI used to drop pre-configured cap_usd/cap_jobs (set only NULL)."""
    _init(tmp_path)
    (tmp_path / "evolver.toml").write_text(_CAPPED_TOML, encoding="utf-8")

    res = runner.invoke(app, ["backend", "enable", "latecap", "--project", str(tmp_path)])
    assert res.exit_code == 0, res.output

    st = Store(tmp_path / "evolver.db")
    try:
        row = st.backend_row("latecap")
        assert row is not None and row["enabled"], "backend should be enabled"
        assert row["cap_usd"] == 1.25, "configured cap_usd must survive a late enable"
        assert row["cap_jobs"] == 7, "configured cap_jobs must survive a late enable"
    finally:
        st.close()


def test_enable_cli_caps_override_config(tmp_path):
    """An explicit --cap-usd on enable wins over config; an unspecified cap still comes from config."""
    _init(tmp_path)
    (tmp_path / "evolver.toml").write_text(_CAPPED_TOML, encoding="utf-8")

    res = runner.invoke(app, ["backend", "enable", "latecap", "--cap-usd", "9.0",
                              "--project", str(tmp_path)])
    assert res.exit_code == 0, res.output

    st = Store(tmp_path / "evolver.db")
    try:
        row = st.backend_row("latecap")
        assert row["cap_usd"] == 9.0, "CLI --cap-usd must override the configured cap"
        assert row["cap_jobs"] == 7, "unspecified cap_jobs still comes from config"
    finally:
        st.close()


def test_enable_without_rates_creates_no_bucket(tmp_path):
    """A backend with no tpm/rpm must not get a spurious bucket (don't over-limit)."""
    _init(tmp_path)
    (tmp_path / "evolver.toml").write_text(
        '[backends.plain]\nenabled = false\nkind = "stub"\n', encoding="utf-8")

    res = runner.invoke(app, ["backend", "enable", "plain", "--project", str(tmp_path)])
    assert res.exit_code == 0, res.output

    st = Store(tmp_path / "evolver.db")
    try:
        assert st.rate_bucket("plain") is None
    finally:
        st.close()


# ---- zero-price cost-cap gap: `backend enable` must refuse an unpriced config-driven backend ----
# When price_in/price_out are both unset-or-zero on an openai_compat/azure/anthropic backend,
# cost_usd always computes to 0.0 regardless of real token usage (openai_compat.py / anthropic_api.py
# both do `(tokens/1000) * usd_per_1k_*`), so backend_state.spent_usd never increments and
# cap_usd/global_cap_usd enforcement never trips -- the governor is silently inert, not just
# mis-displaying a dollar figure. `backend enable` must refuse unless the operator explicitly
# opts in with --i-know-price-is-zero.

_UNPRICED_TOML = """
[backends.nopricenopay]
enabled = false
kind = "openai_compat"
base_url = "https://api.example.com/v1"
model = "some-model"
key_env = "EXAMPLE_API_KEY"
"""


def test_enable_refuses_unpriced_config_driven_backend(tmp_path):
    """openai_compat with no price_in/price_out configured must be refused (cap_usd would be inert)."""
    _init(tmp_path)
    (tmp_path / "evolver.toml").write_text(_UNPRICED_TOML, encoding="utf-8")

    res = runner.invoke(app, ["backend", "enable", "nopricenopay", "--project", str(tmp_path)])

    assert res.exit_code != 0, res.output
    assert "price" in res.output.lower()

    st = Store(tmp_path / "evolver.db")
    try:
        row = st.backend_row("nopricenopay")
        assert row is None or not row["enabled"], "refused enable must not actually enable"
    finally:
        st.close()


def test_enable_override_flag_bypasses_price_refusal(tmp_path):
    """--i-know-price-is-zero lets the operator explicitly opt into an unpriced backend."""
    _init(tmp_path)
    (tmp_path / "evolver.toml").write_text(_UNPRICED_TOML, encoding="utf-8")

    res = runner.invoke(app, ["backend", "enable", "nopricenopay", "--i-know-price-is-zero",
                              "--project", str(tmp_path)])
    assert res.exit_code == 0, res.output

    st = Store(tmp_path / "evolver.db")
    try:
        row = st.backend_row("nopricenopay")
        assert row is not None and row["enabled"], "override flag must allow the enable to go through"
    finally:
        st.close()


_PRICED_TOML = """
[backends.pricedok]
enabled = false
kind = "openai_compat"
base_url = "https://api.example.com/v1"
model = "some-model"
key_env = "EXAMPLE_API_KEY"
price_in = 0.001
price_out = 0.002
"""


def test_enable_priced_backend_succeeds_without_override(tmp_path):
    """A properly-configured non-zero price must enable normally -- no false positive, no regression."""
    _init(tmp_path)
    (tmp_path / "evolver.toml").write_text(_PRICED_TOML, encoding="utf-8")

    res = runner.invoke(app, ["backend", "enable", "pricedok", "--project", str(tmp_path)])
    assert res.exit_code == 0, res.output

    st = Store(tmp_path / "evolver.db")
    try:
        row = st.backend_row("pricedok")
        assert row is not None and row["enabled"]
    finally:
        st.close()


_QUOTA_TOML = """
[backends.claude_code]
enabled = false
model = "sonnet"
"""


def test_enable_quota_metered_backend_unaffected_by_price_check(tmp_path):
    """claude_code (no `kind` -- routed by name, hardcoded quota-metered pricing) needs no override.

    The price check must be scoped to config-driven kinds (openai_compat/azure/anthropic) only --
    claude_code/codex/agy are genuinely quota/subscription-metered, not a pricing gap."""
    _init(tmp_path)
    (tmp_path / "evolver.toml").write_text(_QUOTA_TOML, encoding="utf-8")

    res = runner.invoke(app, ["backend", "enable", "claude_code", "--project", str(tmp_path)])
    assert res.exit_code == 0, res.output

    st = Store(tmp_path / "evolver.db")
    try:
        row = st.backend_row("claude_code")
        assert row is not None and row["enabled"]
    finally:
        st.close()
