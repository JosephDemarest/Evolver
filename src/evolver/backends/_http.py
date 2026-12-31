"""Shared HTTP POST with backoff on 429 / 5xx, honoring the Retry-After header.

Complements the proactive token-bucket rate limiter: even with client-side pacing,
a 429 can happen (estimate error, or other clients sharing the quota). This retries
a few times with the server-suggested delay before giving up.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import httpx

# Honor a server's Retry-After, but only briefly. A free-tier 429 often carries a long
# Retry-After (minutes–hours until a daily/token quota resets); sleeping that long would park
# the worker on ONE backend when the swarm has many others (incl. rate-limit-free local Ollama)
# to route around it. So cap the honored delay low: wait a short beat, retry, and if it's still
# 429 after max_retries, give up and let this generation fail so the worker moves to the next
# job (which may pick a healthy backend). Prevents a quota-exhausted backend from freezing the swarm.
_RETRY_AFTER_CAP_S = 20.0
# A 429 means "busy now" — honor at most this long before giving up so the worker can reroute
# to another backend (the swarm has many, incl. rate-limit-free local Ollama) instead of waiting.
_RL_FASTFAIL_S = 2.0


def _retry_after(resp: httpx.Response, attempt: int) -> float:
    """Seconds to wait before retrying, from the Retry-After header when present.

    Retry-After may be either an integer count of seconds OR an HTTP-date (RFC 7231). Honor
    both — numeric clamped to [0, _RETRY_AFTER_CAP_S]; a date converted to seconds-until-then
    (floored at 0, clamped the same way). The caller (post_json) applies a tighter cap still for
    429s (_RL_FASTFAIL_S) — this function only enforces the looser 5xx/general ceiling. When the
    header is absent or unparseable, falls back to exponential backoff capped at a fixed 30s (not
    _RETRY_AFTER_CAP_S — a distinct, smaller bound; harmless in practice since post_json's outer
    cap re-clamps every return value from this function regardless). Always returns float seconds.
    """
    ra = resp.headers.get("retry-after")
    if ra:
        ra = ra.strip()
        try:                                        # numeric form: seconds
            return min(max(float(ra), 0.0), _RETRY_AFTER_CAP_S)
        except ValueError:
            pass
        try:                                        # HTTP-date form: wait until that instant
            when = parsedate_to_datetime(ra)
            if when is not None:
                if when.tzinfo is None:             # RFC dates are GMT; treat naive as UTC
                    when = when.replace(tzinfo=timezone.utc)
                secs = (when - datetime.now(timezone.utc)).total_seconds()
                return min(max(secs, 0.0), _RETRY_AFTER_CAP_S)
        except (TypeError, ValueError):
            pass
    return min(2.0 ** attempt, 30.0)                # no/garbage header → exponential backoff


def post_json(url: str, body: dict, headers: dict, timeout: float,
              max_retries: int = 3) -> httpx.Response:
    """POST JSON, retrying on 429/5xx with Retry-After backoff. Returns the final response."""
    resp = httpx.post(url, json=body, headers=headers, timeout=timeout)
    for attempt in range(max_retries):
        if resp.status_code != 429 and resp.status_code < 500:
            return resp
        # 429 = backend busy / rate-limited: do NOT park the worker honoring a long Retry-After.
        # Sleep only a brief beat — the caller cools this backend down (is_available -> False for
        # a window) and reroutes the swarm to a healthy backend. 5xx = a transient server error
        # worth a longer backoff retry.
        cap = _RL_FASTFAIL_S if resp.status_code == 429 else _RETRY_AFTER_CAP_S
        time.sleep(min(_retry_after(resp, attempt), cap))
        resp = httpx.post(url, json=body, headers=headers, timeout=timeout)
    return resp
