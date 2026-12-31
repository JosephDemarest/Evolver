"""Build and serve backend instances from config.

Two ways a backend entry is resolved:
  - a built-in NAME (stub/local/agy/codex/claude_code) with no `kind`, or
  - any name with a `kind` field selecting a generic adapter:
        kind = "openai_compat"  -> OpenAICompatBackend (OpenAI/OpenRouter/DeepSeek/Together/Groq/vLLM)
        kind = "azure"          -> OpenAICompatBackend with flavor=azure (Azure AI Foundry)
        kind = "anthropic"      -> AnthropicBackend (Claude API)

So a user can add `[backends.azure_gpt52]`, `[backends.openrouter]`, `[backends.deepseek]`,
`[backends.claude_api]`, etc. — any API they choose — without code changes.
"""
from __future__ import annotations

from .anthropic_api import AnthropicBackend
from .base import AgentBackend
from .claude_code import ClaudeCodeBackend
from .codex_cli import CodexCliBackend
from .delegate import DelegateBackend
from .local_http import LocalHttpBackend
from .openai_compat import OpenAICompatBackend
from .stub import StubBackend

# Built-ins keyed by NAME (used when no `kind` is given).
_BUILTIN = {
    "stub": lambda name, cfg: StubBackend(),
    "local": lambda name, cfg: LocalHttpBackend(
        base_url=cfg.get("base_url", "http://localhost:11434"),
        model=cfg.get("model", "qwen2.5-coder:7b"),
        mode=cfg.get("mode", "ollama"), name=name,
        max_tokens=int(cfg.get("max_tokens", 2048)),
    ),
    "agy": lambda name, cfg: DelegateBackend(name, {**cfg, "tool": "agy"}),
    "codex": lambda name, cfg: CodexCliBackend(),
    "claude_code": lambda name, cfg: ClaudeCodeBackend(model=cfg.get("model", "sonnet")),
}

# Generic adapters keyed by `kind` (used for arbitrary named providers).
_KIND = {
    "openai_compat": lambda name, cfg: OpenAICompatBackend(name, cfg),
    "azure": lambda name, cfg: OpenAICompatBackend(name, {**cfg, "flavor": "azure"}),
    "anthropic": lambda name, cfg: AnthropicBackend(name, cfg),
    # multiple local Ollama/vLLM servers (e.g. one per machine) — no key, free
    "ollama": lambda name, cfg: LocalHttpBackend(
        base_url=cfg.get("base_url", "http://localhost:11434"),
        model=cfg.get("model", "qwen2.5-coder:7b"), mode=cfg.get("mode", "ollama"), name=name,
        max_tokens=int(cfg.get("max_tokens", 2048))),
    # extra CLI lanes through the same delegate script (tool + optional model), job-metered
    "delegate": lambda name, cfg: DelegateBackend(name, cfg),
}

# Subset of _KIND whose backend reads price_in/price_out straight from TOML (OpenAICompatBackend /
# AnthropicBackend), as opposed to a hardcoded class attribute (LocalHttpBackend/DelegateBackend are
# genuinely free/quota-metered by design, same as the _BUILTIN claude_code/agy/codex entries above).
# An unset-or-zero price on one of THESE kinds is a config gap, not a deliberate free lane: cost_usd
# = (tokens/1000) * usd_per_1k_* always computes to 0.0, so backend_state.spent_usd never rises and
# cap_usd/global_cap_usd enforcement never trips regardless of real spend. cli.py's `backend enable`
# and controller.py's registry-construction check both key off this tuple so the two enforcement
# points can never drift apart on which kinds are "paid but config-priced."
CONFIG_PRICED_KINDS = ("openai_compat", "azure", "anthropic")


class Registry:
    def __init__(self, backends_cfg: dict[str, dict]):
        self._b: dict[str, AgentBackend] = {}
        self.skipped: dict[str, str] = {}
        for name, cfg in backends_cfg.items():
            cfg = cfg or {}
            kind = cfg.get("kind")
            try:
                if kind and kind in _KIND:
                    self._b[name] = _KIND[kind](name, cfg)
                elif not kind and name in _BUILTIN:
                    self._b[name] = _BUILTIN[name](name, cfg)
                else:
                    self.skipped[name] = f"unknown kind={kind!r}"
            except Exception as e:  # never let one bad provider entry break the whole registry
                self.skipped[name] = str(e)

    def get(self, name: str) -> AgentBackend | None:
        return self._b.get(name)

    def all(self) -> dict[str, AgentBackend]:
        return dict(self._b)

    def names(self) -> list[str]:
        return list(self._b)
