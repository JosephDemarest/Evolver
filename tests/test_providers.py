"""Provider adapters: URL/header construction + registry wiring (no network)."""
from evolver.backends.openai_compat import OpenAICompatBackend, build_chat_request
from evolver.backends.registry import CONFIG_PRICED_KINDS, Registry


def test_azure_url_and_auth():
    url, headers = build_chat_request(
        flavor="azure", base_url="https://res.openai.azure.com/", model="gpt-5.2",
        api_version="2025-04-01-preview", auth_style="api-key", api_key="K", extra_headers={})
    assert url == ("https://res.openai.azure.com/openai/deployments/gpt-5.2/"
                   "chat/completions?api-version=2025-04-01-preview")
    assert headers["api-key"] == "K"
    assert "Authorization" not in headers


def test_openai_bearer():
    url, headers = build_chat_request(
        flavor="openai", base_url="https://api.openai.com/v1", model="gpt-5.1",
        api_version=None, auth_style="bearer", api_key="sk-x", extra_headers={})
    assert url == "https://api.openai.com/v1/chat/completions"
    assert headers["Authorization"] == "Bearer sk-x"


def test_registry_resolves_kinds_and_skips_unknown(monkeypatch):
    reg = Registry({
        "azure_x": {"kind": "azure", "base_url": "https://r.openai.azure.com",
                    "model": "gpt-4.1-mini", "key_env": "AZURE_OPENAI_API_KEY",
                    "api_version": "2024-10-21"},
        "claude_api": {"kind": "anthropic", "model": "claude-opus-4-8",
                       "key_env": "ANTHROPIC_API_KEY"},
        "stub": {"enabled": True},
        "bogus": {"kind": "does-not-exist"},
    })
    assert set(reg.names()) == {"azure_x", "claude_api", "stub"}
    assert "bogus" in reg.skipped
    # API backends are unavailable until their key env var is set
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    assert reg.get("azure_x").is_available() is False
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "k")
    assert reg.get("azure_x").is_available() is True


def test_cost_prices_wired():
    b = OpenAICompatBackend("azure_x", {"flavor": "azure", "price_in": 0.00125,
                                        "price_out": 0.01, "model": "m", "base_url": "u"})
    assert b.usd_per_1k_in == 0.00125 and b.usd_per_1k_out == 0.01
    assert b.can_write is False


def test_shipped_azure_v1_entries_authenticate_with_api_key():
    """The Azure v1 (kind=openai_compat, .../openai/v1) entries
    in the SHIPPED default config must build the `api-key` header — NOT Authorization: Bearer —
    per docs/PROVIDERS.md. Without an explicit auth_style they silently defaulted to bearer."""
    from evolver.config import load_config
    backends = load_config(".")["backends"]
    for name in ("azure_gpt54", "azure_gpt54_mini"):
        b = OpenAICompatBackend(name, backends[name])
        _, headers = build_chat_request(
            flavor=b.flavor, base_url=b.base_url, model=b.model, api_version=b.api_version,
            auth_style=b.auth_style, api_key="K", extra_headers=b.extra_headers)
        assert headers.get("api-key") == "K", f"{name} must authenticate with the api-key header"
        assert "Authorization" not in headers, f"{name} must not use Authorization: Bearer"


def test_openai_compat_auto_api_key_for_azure_host():
    """Defense-in-depth: a kind=openai_compat backend pointed at an Azure host with NO explicit
    auth_style still resolves to api-key (the v1 surface default), while non-Azure hosts stay
    bearer. An explicit auth_style always wins (Entra-ID users can still force bearer)."""
    az = OpenAICompatBackend("az_v1", {"base_url": "https://x.services.ai.azure.com/openai/v1",
                                       "model": "m"})
    assert az.auth_style == "api-key"
    oai = OpenAICompatBackend("oai", {"base_url": "https://api.openai.com/v1", "model": "m"})
    assert oai.auth_style == "bearer"
    forced = OpenAICompatBackend("az_aad", {"base_url": "https://x.azure.com/openai/v1",
                                            "model": "m", "auth_style": "bearer"})
    assert forced.auth_style == "bearer"


# ---- 8b: the evolver.toml-hand-edit path bypasses `backend enable` entirely ----------------------
# A user can add `[backends.x]` with `enabled = true` straight into evolver.toml and construct/run
# Evolver without ever calling the CLI's `backend enable` (which is where the hard-block check
# lives). Registry construction time (Evolver.__init__) is the complementary enforcement point:
# it must WARN (not raise) via the blackboard so the gap is visible without risking an abort of a
# legitimately-free custom backend the user didn't think to price.

_UNPRICED_ENABLED_TOML = """
[backends.handedited]
enabled = true
kind = "openai_compat"
base_url = "https://api.example.com/v1"
model = "some-model"
key_env = "EXAMPLE_API_KEY"
"""


def test_registry_construction_warns_on_enabled_unpriced_backend(tmp_path):
    """Hand-editing evolver.toml to enable an unpriced openai_compat backend must post a blackboard
    warning at Evolver() construction time -- the CLI-bypass complement to backend_enable's hard
    block. Must NOT raise (a raise here could break a legitimately-free custom backend).

    Realistic sequencing: the project is already initialized (schema exists) BEFORE the hand-edit,
    same as `test_backend_enable.py`'s "backend added after init" scenario -- 8b's whole premise is
    a user editing evolver.toml on an existing project, not a first-ever `evolver init`."""
    from evolver.controller import Evolver

    Evolver(str(tmp_path), "example_vecops").init_project()
    (tmp_path / "evolver.toml").write_text(_UNPRICED_ENABLED_TOML, encoding="utf-8")

    ev = Evolver(str(tmp_path), "example_vecops")
    try:
        posts = ev.store.recent_posts(limit=20, kinds=("warning",))
        bodies = [p["body"] for p in posts]
        assert any("handedited" in b and "price" in b.lower() for b in bodies), bodies
    finally:
        ev.close()


_PRICED_ENABLED_TOML = """
[backends.handeditedpriced]
enabled = true
kind = "openai_compat"
base_url = "https://api.example.com/v1"
model = "some-model"
key_env = "EXAMPLE_API_KEY"
price_in = 0.001
price_out = 0.002
"""


def test_registry_construction_no_warning_for_priced_backend(tmp_path):
    """A properly-priced hand-edited backend must not trigger the zero-price warning (no false
    positive)."""
    from evolver.controller import Evolver

    Evolver(str(tmp_path), "example_vecops").init_project()
    (tmp_path / "evolver.toml").write_text(_PRICED_ENABLED_TOML, encoding="utf-8")

    ev = Evolver(str(tmp_path), "example_vecops")
    try:
        posts = ev.store.recent_posts(limit=20, kinds=("warning",))
        bodies = [p["body"] for p in posts]
        assert not any("handeditedpriced" in b for b in bodies), bodies
    finally:
        ev.close()


def test_registry_construction_no_warning_for_disabled_unpriced_backend(tmp_path):
    """An unpriced backend that is NOT enabled is dormant either way -- warning would be pure noise
    (the shipped config/default.toml ships 12 such backends, all enabled=false)."""
    from evolver.controller import Evolver

    Evolver(str(tmp_path), "example_vecops").init_project()
    toml = _UNPRICED_ENABLED_TOML.replace("enabled = true", "enabled = false")
    (tmp_path / "evolver.toml").write_text(toml, encoding="utf-8")

    ev = Evolver(str(tmp_path), "example_vecops")
    try:
        posts = ev.store.recent_posts(limit=20, kinds=("warning",))
        bodies = [p["body"] for p in posts]
        assert not any("handedited" in b for b in bodies), bodies
    finally:
        ev.close()


def test_registry_construction_no_schema_yet_does_not_raise(tmp_path):
    """A first-ever `evolver init` where evolver.toml ALREADY has an enabled+unpriced backend must
    not blow up on the missing `blackboard` table -- Evolver() runs before init_project() creates
    the schema (see cli.py's `init` command), so the warning post is best-effort here, mirroring
    _reconcile_stuck_candidates' existing 'no schema yet' tolerance. Construction must still
    succeed; init_project() afterward must also still succeed."""
    from evolver.controller import Evolver

    (tmp_path / "evolver.toml").write_text(_UNPRICED_ENABLED_TOML, encoding="utf-8")
    ev = Evolver(str(tmp_path), "example_vecops")   # must not raise despite no schema existing yet
    try:
        ev.init_project()                            # must still succeed afterward
    finally:
        ev.close()


def test_config_priced_kinds_excludes_quota_metered_names():
    """claude_code/agy/codex are routed by NAME with no `kind` field at all (registry.py's
    _BUILTIN table) -- they can never appear in CONFIG_PRICED_KINDS since that constant is a
    subset of `kind` values, not backend names. Documents the distinction the gating relies on."""
    assert "claude_code" not in CONFIG_PRICED_KINDS
    assert "codex_cli" not in CONFIG_PRICED_KINDS
    assert "delegate" not in CONFIG_PRICED_KINDS
    assert set(CONFIG_PRICED_KINDS) == {"openai_compat", "azure", "anthropic"}
