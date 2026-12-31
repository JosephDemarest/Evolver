"""Client-side rate limiting — block a worker until the backend's token bucket
has room. The bucket lives in SQLite (`store.rate_try`), so this paces correctly
across both in-process thread workers and standalone worker processes.

Use: `acquire(store, backend, est_tokens)` before a call; `store.rate_reconcile`
after, with (actual - estimated) tokens.
"""
from __future__ import annotations

import time

from .store import Store


class RateLimitTimeout(RuntimeError):
    """Raised when a permit can't be obtained within max_total seconds. The caller must NOT
    dispatch (fail closed) — proceeding would exceed the configured TPM/RPM limit."""


def acquire(store: Store, backend: str, tokens: int, *,
            tpm: int | None = None, rpm: int | None = None,
            cap_sleep: float = 5.0, max_total: float = 300.0) -> float:
    """Block until a request + `tokens` token-permits are available for `backend`.

    `tpm`/`rpm` are the backend's configured caps; passing them lets `rate_try` lazily seed a
    missing bucket so a CONFIGURED backend is always paced (no row != unlimited for it). Backends
    with no caps anywhere stay a no-op (returns 0.0 immediately). Caps a single wait at `cap_sleep`
    (so it re-checks the shared bucket often). FAILS CLOSED: if no permit is obtained within
    `max_total` seconds it RAISES RateLimitTimeout rather than silently dispatching over the limit.
    Returns total seconds waited on success.
    """
    waited = 0.0
    while True:
        wait = store.rate_try(backend, tokens, tpm=tpm, rpm=rpm)
        if wait <= 0.0:
            return waited
        nap = min(wait, cap_sleep)
        time.sleep(nap)
        waited += nap
        if waited >= max_total:
            raise RateLimitTimeout(
                f"{backend}: no rate-limit permit after {waited:.0f}s (need {tokens} tokens)")
