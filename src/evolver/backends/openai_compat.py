"""Generic OpenAI-compatible chat backend.

One adapter for every provider that speaks the OpenAI `chat/completions` shape:
OpenAI, OpenRouter, DeepSeek, Together, Groq, local vLLM, and **Azure AI Foundry**
(Azure OpenAI) via its deployment-URL + api-version + api-key-header variant.

Config-driven; the API key is read from an ENV VAR named by `key_env` (never stored
in config). Cost is computed from real token usage × your configured per-1k prices,
so the USD ledger/cap governs spend — exactly right for Azure credits.
"""
from __future__ import annotations

import os
import time

from ._cooldown import CooldownMixin
from ._http import post_json
from .base import AgentBackend, AgentRequest, AgentResult


def build_chat_request(*, flavor: str, base_url: str, model: str,
                       api_version: str | None, auth_style: str, api_key: str,
                       extra_headers: dict) -> tuple[str, dict]:
    """Pure (testable) URL+headers builder. flavor: 'openai' | 'azure'."""
    base = base_url.rstrip("/")
    headers = {"Content-Type": "application/json", **extra_headers}
    if flavor == "azure":
        url = f"{base}/openai/deployments/{model}/chat/completions"
        if api_version:
            url += f"?api-version={api_version}"
        headers["api-key"] = api_key
    else:
        url = f"{base}/chat/completions"
        if api_version:                      # Azure v1 surface may want ?api-version=preview
            url += f"?api-version={api_version}"
        if auth_style == "api-key":
            headers["api-key"] = api_key
        else:
            headers["Authorization"] = f"Bearer {api_key}"
    return url, headers


class OpenAICompatBackend(CooldownMixin, AgentBackend):
    can_write = False

    def __init__(self, name: str, cfg: dict):
        self.name = name
        self.flavor = cfg.get("flavor", "openai")          # openai | azure
        self.base_url = cfg.get("base_url", "")
        self.model = cfg.get("model", "")                  # Azure: the DEPLOYMENT name
        self.key_env = cfg.get("key_env", "")
        self.api_version = cfg.get("api_version")          # Azure only
        # Azure (deployment-path flavor OR a v1 openai_compat entry pointed at an *.azure.com host)
        # authenticates with the `api-key` header. An explicit auth_style always wins, so Entra-ID
        # users can still force bearer; only the unset case is auto-detected.
        _is_azure = self.flavor == "azure" or ".azure.com" in self.base_url
        self.auth_style = cfg.get("auth_style") or ("api-key" if _is_azure else "bearer")
        self.usd_per_1k_in = float(cfg.get("price_in", 0.0))
        self.usd_per_1k_out = float(cfg.get("price_out", 0.0))
        self.max_tokens = int(cfg.get("max_tokens", 2048))  # ALWAYS cap output so cost is bounded
        self.timeout = int(cfg.get("timeout_s", 120))
        self.max_retries = int(cfg.get("max_retries", 3))           # 429/5xx backoff
        self.min_interval_s = float(cfg.get("min_interval_s", 0.0))  # crude per-call throttle
        self.extra_headers = dict(cfg.get("extra_headers", {}))
        if cfg.get("referer"):   # OpenRouter attribution (optional)
            self.extra_headers["HTTP-Referer"] = cfg["referer"]
        if cfg.get("title"):
            self.extra_headers["X-Title"] = cfg["title"]
        self._last = 0.0
        self._init_cooldown(cfg)   # 429/5xx parks this backend so the swarm reroutes off it

    def _key(self) -> str:
        return os.environ.get(self.key_env, "") if self.key_env else ""

    def is_available(self) -> bool:
        # A 429/5xx parks this backend for cooldown_s so choose_backend() picks a healthy one
        # (esp. the rate-limit-free local Ollama). Self-heals: it becomes eligible again after.
        if self._cooling_down():
            return False
        return bool(self.base_url and self.model and self._key())

    def run(self, req: AgentRequest) -> AgentResult:
        if self.min_interval_s > 0:
            wait = self.min_interval_s - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
        url, headers = build_chat_request(
            flavor=self.flavor, base_url=self.base_url, model=self.model,
            api_version=self.api_version, auth_style=self.auth_style,
            api_key=self._key(), extra_headers=self.extra_headers)
        msgs = ([{"role": "system", "content": req.system}] if req.system else []) + \
               [{"role": "user", "content": req.prompt}]
        max_out = req.max_tokens or self.max_tokens  # never send an unbounded request
        body: dict = {"model": self.model, "messages": msgs, "max_tokens": max_out}
        t0 = time.monotonic()
        try:
            r = post_json(url, body, headers, req.timeout_s or self.timeout, self.max_retries)
            # gpt-5.x / o-series reject `max_tokens` -> retry with `max_completion_tokens`
            if (r.status_code == 400
                    and "max_completion_tokens" in r.text.lower()):
                body.pop("max_tokens", None)
                body["max_completion_tokens"] = max_out
                r = post_json(url, body, headers, req.timeout_s or self.timeout, self.max_retries)
            self._last = time.monotonic()
            if r.status_code >= 400:
                # Rate-limited (429) or server-busy (5xx): park this backend briefly so the
                # swarm reroutes. 4xx config errors (400/401/403) are NOT cooled — surface them.
                self._record_status(r.status_code)
                return AgentResult(ok=False, backend=self.name, role=req.role,
                                   error=f"HTTP {r.status_code}: {r.text[:300]}",
                                   elapsed_s=time.monotonic() - t0, exit_code=r.status_code)
            d = r.json()
            text = d["choices"][0]["message"]["content"]
            u = d.get("usage", {}) or {}
            tin = u.get("prompt_tokens", 0)
            tout = u.get("completion_tokens", 0)
            cost = (tin / 1000) * self.usd_per_1k_in + (tout / 1000) * self.usd_per_1k_out
            return AgentResult(ok=bool(text), text=text, backend=self.name, role=req.role,
                               tokens_in=tin, tokens_out=tout, cost_usd=cost,
                               elapsed_s=time.monotonic() - t0)
        except Exception as e:
            return AgentResult(ok=False, backend=self.name, role=req.role,
                               error=str(e), elapsed_s=time.monotonic() - t0)
