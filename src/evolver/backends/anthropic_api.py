"""Claude API (Anthropic Messages API) backend — native shape, via httpx.

`POST {base_url}/v1/messages` with `x-api-key` + `anthropic-version: 2023-06-01`.
Cost is computed from `usage.{input_tokens,output_tokens}` × configured prices.

Note: for a Claude-ONLY project, the official `anthropic` Python SDK is the
recommended path (streaming, retries, typed errors, prompt caching). This adapter
exists so Claude is one interchangeable backend in Evolver's uniform interface; it
deliberately sends a minimal body — no `temperature`/`top_p`/`budget_tokens`, which
current Opus / Fable models reject.

Model IDs (per the claude-api reference): claude-opus-4-8 ($5/$25 per MTok),
claude-sonnet-4-6 ($3/$15), claude-haiku-4-5 ($1/$5), claude-fable-5 ($10/$50).
"""
from __future__ import annotations

import os
import time

from ._cooldown import CooldownMixin
from ._http import post_json
from .base import AgentBackend, AgentRequest, AgentResult


class AnthropicBackend(CooldownMixin, AgentBackend):
    can_write = False

    def __init__(self, name: str, cfg: dict):
        self.name = name
        self.base_url = cfg.get("base_url", "https://api.anthropic.com")
        self.model = cfg.get("model", "claude-opus-4-8")
        self.key_env = cfg.get("key_env", "ANTHROPIC_API_KEY")
        self.version = cfg.get("anthropic_version", "2023-06-01")
        self.usd_per_1k_in = float(cfg.get("price_in", 0.005))
        self.usd_per_1k_out = float(cfg.get("price_out", 0.025))
        self.max_tokens = int(cfg.get("max_tokens", 4096))
        self.timeout = int(cfg.get("timeout_s", 120))
        self.max_retries = int(cfg.get("max_retries", 3))   # 429/5xx backoff
        self._init_cooldown(cfg)   # 429/5xx parks this backend so the swarm reroutes off it

    def _key(self) -> str:
        return os.environ.get(self.key_env, "")

    def is_available(self) -> bool:
        # A 429/5xx parks this backend for cooldown_s so choose_backend() picks a healthy one.
        # Self-heals: it becomes eligible again after (mirrors OpenAICompatBackend).
        if self._cooling_down():
            return False
        return bool(self._key())

    def run(self, req: AgentRequest) -> AgentResult:
        url = f"{self.base_url.rstrip('/')}/v1/messages"
        headers = {"x-api-key": self._key(), "anthropic-version": self.version,
                   "content-type": "application/json"}
        body: dict = {
            "model": req.model or self.model,
            "max_tokens": req.max_tokens or self.max_tokens,
            "messages": [{"role": "user", "content": req.prompt}],
        }
        if req.system:
            body["system"] = req.system
        t0 = time.monotonic()
        try:
            r = post_json(url, body, headers, req.timeout_s or self.timeout, self.max_retries)
            if r.status_code >= 400:
                # Rate-limited (429) or server-busy (5xx): park this backend briefly so the
                # swarm reroutes. 4xx config errors (400/401/403) are NOT cooled — surface them.
                self._record_status(r.status_code)
                return AgentResult(ok=False, backend=self.name, role=req.role,
                                   error=f"HTTP {r.status_code}: {r.text[:300]}",
                                   elapsed_s=time.monotonic() - t0, exit_code=r.status_code)
            d = r.json()
            text = "".join(b.get("text", "") for b in d.get("content", [])
                           if b.get("type") == "text")
            u = d.get("usage", {}) or {}
            tin = u.get("input_tokens", 0)
            tout = u.get("output_tokens", 0)
            cost = (tin / 1000) * self.usd_per_1k_in + (tout / 1000) * self.usd_per_1k_out
            return AgentResult(ok=bool(text), text=text, backend=self.name, role=req.role,
                               tokens_in=tin, tokens_out=tout, cost_usd=cost,
                               elapsed_s=time.monotonic() - t0, raw={"stop_reason": d.get("stop_reason")})
        except Exception as e:
            return AgentResult(ok=False, backend=self.name, role=req.role,
                               error=str(e), elapsed_s=time.monotonic() - t0)
