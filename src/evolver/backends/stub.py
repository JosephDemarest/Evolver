"""Offline, deterministic, zero-cost backend.

Exists so the whole loop can run end-to-end with NO API calls and NO quota spend
(the MVP acceptance test). It is `can_write=True` so it can stand in for a builder.
It returns content the controller seeds into `req.meta` for the demo task, or a
sensible canned response per role. Never used for real improvement work.
"""
from __future__ import annotations

import json
import time

from .base import AgentBackend, AgentRequest, AgentResult, Role


class StubBackend(AgentBackend):
    name = "stub"
    can_write = True
    usd_per_1k_in = 0.0
    usd_per_1k_out = 0.0

    def is_available(self) -> bool:
        return True

    def run(self, req: AgentRequest) -> AgentResult:
        t0 = time.monotonic()
        text = ""
        if req.role == Role.PROPOSER:
            text = req.meta.get("stub_hypothesis") or json.dumps(
                {"hypothesis": "vectorize the hot loop", "rationale": "interpreter overhead",
                 "target_files": ["solution.py"], "risk": "low"}
            )
        elif req.role == Role.BUILDER:
            # The controller pre-selects which canned solution variant to emit.
            text = req.meta.get("stub_solution", "")
        elif req.role == Role.VERIFIER:
            text = req.meta.get("stub_verdict") or json.dumps(
                {"agree": True, "note": "stub critic defers to the deterministic harness"}
            )
        else:
            text = req.meta.get("stub_text", "ok")
        return AgentResult(
            ok=bool(text), text=text, backend=self.name, role=req.role,
            cost_usd=0.0, elapsed_s=time.monotonic() - t0, exit_code=0,
        )
