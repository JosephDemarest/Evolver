"""Local model adapter — Ollama (/api/chat) or any OpenAI-compatible server (vLLM).

Free (no $ cost). Read-only by default (returns text). This is the backend the
cost policy prefers, so the swarm can iterate cheaply and only escalate to a
premium backend when you explicitly enable one.
"""
from __future__ import annotations

import time

import httpx

from ._availability_cache import CachedAvailabilityMixin
from .base import AgentBackend, AgentRequest, AgentResult


class LocalHttpBackend(CachedAvailabilityMixin, AgentBackend):
    name = "local"
    can_write = False
    usd_per_1k_in = 0.0
    usd_per_1k_out = 0.0

    def __init__(self, base_url: str = "http://localhost:11434",
                 model: str = "qwen2.5-coder:7b", mode: str = "ollama",
                 name: str = "local", max_tokens: int = 2048):
        self.name = name  # a named server (e.g. "remote_ollama") keeps its identity for attribution
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.mode = mode  # "ollama" | "openai"
        self.max_tokens = max_tokens  # ALWAYS cap output (2048, matching other backends —
        # deliberately NOT Ollama's own much smaller internal default of 128)
        self._init_availability_cache()   # is_available() is called on every dispatch;
        # cache the httpx.get probe so we don't block on an HTTP round trip every time.

    def _probe_available(self) -> bool:
        try:
            url = (f"{self.base_url}/api/tags" if self.mode == "ollama"
                   else f"{self.base_url}/v1/models")
            return httpx.get(url, timeout=5).status_code == 200
        except Exception:
            return False

    def run(self, req: AgentRequest) -> AgentResult:
        msgs = ([{"role": "system", "content": req.system}] if req.system else []) + \
               [{"role": "user", "content": req.prompt}]
        t0 = time.monotonic()
        try:
            if self.mode == "ollama":
                max_out = req.max_tokens or self.max_tokens  # never send an unbounded request
                r = httpx.post(f"{self.base_url}/api/chat",
                               json={"model": req.model or self.model, "messages": msgs,
                                     "stream": False,
                                     "options": {"num_predict": max_out}}, timeout=req.timeout_s)
                d = r.json()
                text = d["message"]["content"]
                tin, tout = d.get("prompt_eval_count", 0), d.get("eval_count", 0)
            else:
                r = httpx.post(f"{self.base_url}/v1/chat/completions",
                               json={"model": req.model or self.model, "messages": msgs,
                                     "max_tokens": req.max_tokens or 2048}, timeout=req.timeout_s)
                d = r.json()
                text = d["choices"][0]["message"]["content"]
                u = d.get("usage", {}) or {}
                tin, tout = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
            return AgentResult(ok=bool(text), text=text, backend=self.name, role=req.role,
                               tokens_in=tin, tokens_out=tout, cost_usd=0.0,
                               elapsed_s=time.monotonic() - t0)
        except Exception as e:
            return AgentResult(ok=False, backend=self.name, role=req.role,
                               error=str(e), elapsed_s=time.monotonic() - t0)
