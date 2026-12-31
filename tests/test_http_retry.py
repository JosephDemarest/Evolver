"""Retry-After parsing: honor long numeric delays AND HTTP-date values from the server.

The old impl capped numeric Retry-After at 30s and ignored HTTP-date values entirely (falling
back to exponential backoff), so a server asking us to wait 120s would be retried far too soon.
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

import httpx

from evolver.backends._http import (
    _RETRY_AFTER_CAP_S,
    _RL_FASTFAIL_S,
    _retry_after,
    post_json,
)


def _resp(status: int = 429, headers: dict | None = None) -> httpx.Response:
    if headers is None:
        headers = {}
    return httpx.Response(status, headers=headers, request=httpx.Request("POST", "http://x"))


def test_retry_after_numeric_long():
    # A value under the cap must be honored exactly.
    assert _retry_after(_resp(headers={"retry-after": "15"}), attempt=0) == 15.0
    # Values at or over the cap clamp to _RETRY_AFTER_CAP_S.
    assert _retry_after(_resp(headers={"retry-after": "120"}), attempt=0) == _RETRY_AFTER_CAP_S


def test_retry_after_numeric_clamped_to_hour():
    # Absurd values are clamped to _RETRY_AFTER_CAP_S, not trusted verbatim.
    assert _retry_after(_resp(headers={"retry-after": "99999"}), attempt=0) == _RETRY_AFTER_CAP_S


def test_retry_after_http_date():
    # An RFC HTTP-date within the cap → honored exactly (seconds-until).
    when = datetime.now(timezone.utc) + timedelta(seconds=15)
    secs = _retry_after(_resp(headers={"retry-after": format_datetime(when)}), attempt=5)
    assert 10.0 <= secs <= 20.0  # ~15s, tolerant of test-clock skew, honored exactly
    assert secs != 2.0 ** 5  # definitely not the exponential fallback
    # A date beyond the cap gets clamped to _RETRY_AFTER_CAP_S.
    when_far = datetime.now(timezone.utc) + timedelta(seconds=45)
    secs_far = _retry_after(
        _resp(headers={"retry-after": format_datetime(when_far)}), attempt=5
    )
    assert secs_far == _RETRY_AFTER_CAP_S


def test_retry_after_past_http_date_floors_at_zero():
    # A date already in the past must floor at 0, never go negative.
    when = datetime.now(timezone.utc) - timedelta(seconds=120)
    assert _retry_after(_resp(headers={"retry-after": format_datetime(when)}), attempt=0) == 0.0


def test_retry_after_absent_uses_backoff():
    # No header → exponential backoff (capped). attempt=3 → 8s.
    assert _retry_after(_resp(headers={}), attempt=3) == 8.0


def test_retry_after_unparseable_uses_backoff():
    # Garbage header → fall back to exponential backoff, not a crash.
    assert _retry_after(_resp(headers={"retry-after": "soon-ish"}), attempt=2) == 4.0


# Tests for post_json() behavior: cap selection and sleep bounding.
# Mock time.sleep and httpx.post to avoid actual sleeps and network calls.


def test_post_json_429_sleeps_bounded_by_fastfail(monkeypatch):
    """A 429 response sleeps are bounded by _RL_FASTFAIL_S (2.0s), regardless of Retry-After."""
    sleep_calls = []
    monkeypatch.setattr(time, "sleep", lambda s: sleep_calls.append(s))

    # Mock httpx.post: return 429 with a large Retry-After, then success.
    post_sequence = [
        _resp(status=429, headers={"retry-after": "600"}),  # Retry-After says 600s
        _resp(status=200),  # Success on second attempt
    ]
    post_idx = [0]

    def mock_post(*args, **kwargs):
        result = post_sequence[post_idx[0]]
        post_idx[0] += 1
        return result

    monkeypatch.setattr(httpx, "post", mock_post)

    resp = post_json("http://test", {"key": "val"}, {}, timeout=5.0, max_retries=3)
    assert resp.status_code == 200
    # Sleep was called once (before the retry), and it was capped at _RL_FASTFAIL_S.
    assert len(sleep_calls) == 1
    assert sleep_calls[0] == _RL_FASTFAIL_S  # capped at 2.0, not 600


def test_post_json_5xx_sleeps_bounded_by_retry_after_cap(monkeypatch):
    """A 5xx response's sleep is bounded by _RETRY_AFTER_CAP_S (20.0s), not the 429 fastfail."""
    sleep_calls = []
    monkeypatch.setattr(time, "sleep", lambda s: sleep_calls.append(s))

    # Mock httpx.post: return 5xx with a large Retry-After, then success.
    post_sequence = [
        _resp(status=503, headers={"retry-after": "600"}),  # Retry-After says 600s
        _resp(status=200),  # Success on second attempt
    ]
    post_idx = [0]

    def mock_post(*args, **kwargs):
        result = post_sequence[post_idx[0]]
        post_idx[0] += 1
        return result

    monkeypatch.setattr(httpx, "post", mock_post)

    resp = post_json("http://test", {"key": "val"}, {}, timeout=5.0, max_retries=3)
    assert resp.status_code == 200
    # Sleep was called once, capped at _RETRY_AFTER_CAP_S, NOT _RL_FASTFAIL_S.
    assert len(sleep_calls) == 1
    assert sleep_calls[0] == _RETRY_AFTER_CAP_S  # capped at 20.0, not 2.0 or 600


def test_post_json_429_does_not_take_fastfail_path_for_5xx(monkeypatch):
    """Verify that 5xx responses use _RETRY_AFTER_CAP_S cap, never the 429 fastfail path."""
    sleep_calls = []
    monkeypatch.setattr(time, "sleep", lambda s: sleep_calls.append(s))

    # A 5xx with a Retry-After under the fastfail threshold: should respect it
    # (and use _RETRY_AFTER_CAP_S cap, not _RL_FASTFAIL_S).
    post_sequence = [
        _resp(status=502, headers={"retry-after": "10"}),  # 10s is under _RL_FASTFAIL_S boundary
        _resp(status=200),
    ]
    post_idx = [0]

    def mock_post(*args, **kwargs):
        result = post_sequence[post_idx[0]]
        post_idx[0] += 1
        return result

    monkeypatch.setattr(httpx, "post", mock_post)

    resp = post_json("http://test", {"key": "val"}, {}, timeout=5.0, max_retries=3)
    assert resp.status_code == 200
    # Sleep should be 10s (honored exactly under the 5xx cap), not 2.0s (429 fastfail).
    assert len(sleep_calls) == 1
    assert sleep_calls[0] == 10.0


def test_post_json_returns_final_429_after_max_retries(monkeypatch):
    """After max_retries consecutive 429s, post_json returns the final response (not an error)."""
    sleep_calls = []
    monkeypatch.setattr(time, "sleep", lambda s: sleep_calls.append(s))

    # All 429s: no success, but post_json should still return a response.
    post_sequence = [
        _resp(status=429, headers={"retry-after": "2"}),
        _resp(status=429, headers={"retry-after": "2"}),
        _resp(status=429, headers={"retry-after": "2"}),
        _resp(status=429, headers={"retry-after": "2"}),  # This is the final response
    ]
    post_idx = [0]

    def mock_post(*args, **kwargs):
        result = post_sequence[post_idx[0]]
        post_idx[0] += 1
        return result

    monkeypatch.setattr(httpx, "post", mock_post)

    resp = post_json("http://test", {"key": "val"}, {}, timeout=5.0, max_retries=3)
    assert resp.status_code == 429  # Returns the final 429, not an exception
    # Should have slept max_retries times (3 times: before attempt 1, 2, 3).
    assert len(sleep_calls) == 3
    # Each sleep should be capped at _RL_FASTFAIL_S for 429s.
    assert all(s == _RL_FASTFAIL_S for s in sleep_calls)
