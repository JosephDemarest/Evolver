"""Per-backend token bucket: burst, throttle, time-refill, no-deadlock, unlimited."""
import time

import pytest

from evolver.ratelimit import acquire
from evolver.store import Store


def _store(tmp_path):
    st = Store(tmp_path / "evolver.db")
    st.init_schema()
    return st


def test_burst_then_throttle(tmp_path):
    st = _store(tmp_path)
    st.ensure_rate_bucket("api", tpm=600, rpm=60)      # 10 tok/s, 1 req/s
    assert st.rate_try("api", 600) == 0.0              # full bucket fits the burst
    assert st.rate_try("api", 60) > 0.0                # drained -> must wait


def test_unlimited_when_no_caps(tmp_path):
    st = _store(tmp_path)
    st.ensure_rate_bucket("free", tpm=None, rpm=None)  # both None = unlimited
    assert st.rate_try("free", 10_000_000) == 0.0
    assert st.rate_try("missing", 999) == 0.0          # no bucket row at all = unlimited


def test_refill_over_time(tmp_path):
    st = _store(tmp_path)
    st.ensure_rate_bucket("api", tpm=6000, rpm=600)    # 100 tok/s
    st.rate_try("api", 6000, now=1000.0)               # drain
    assert st.rate_try("api", 1000, now=1000.0) > 0.0  # empty -> wait
    assert st.rate_try("api", 1000, now=1020.0) == 0.0 # +20s => +2000 tokens => fits


def test_giant_call_does_not_deadlock(tmp_path):
    st = _store(tmp_path)
    st.ensure_rate_bucket("api", tpm=1000, rpm=100)
    # a single call larger than the whole per-minute budget is clamped, not a deadlock
    assert st.rate_try("api", 5000) == 0.0


def test_acquire_fast_when_available(tmp_path):
    st = _store(tmp_path)
    st.ensure_rate_bucket("api", tpm=100000, rpm=10000)
    t0 = time.monotonic()
    acquire(st, "api", 100)
    assert time.monotonic() - t0 < 1.0


def test_reconcile_puts_bucket_in_debt(tmp_path):
    st = _store(tmp_path)
    st.ensure_rate_bucket("api", tpm=1000, rpm=100)
    st.rate_try("api", 100, now=2000.0)                # leaves ~900 tokens
    st.rate_reconcile("api", 1000)                     # we actually used 1000 more than est
    row = st.rate_bucket("api")
    assert row["tokens_avail"] < 0                     # in debt -> next calls wait


# --- audit fix D: no-row bypass closed for CONFIGURED backends ----------------
def test_missing_bucket_with_configured_caps_does_not_bypass(tmp_path):
    """A configured backend (caps supplied) with no pre-seeded bucket must NOT bypass the limit:
    rate_try lazily creates the bucket and paces it. After a full-budget burst the next call waits."""
    st = _store(tmp_path)
    # No ensure_rate_bucket — the row is absent, but the caller supplies the configured caps.
    assert st.rate_bucket("api") is None
    assert st.rate_try("api", 600, now=1000.0, tpm=600, rpm=60) == 0.0   # seeds + acquires
    assert st.rate_bucket("api") is not None                            # bucket now exists
    assert st.rate_try("api", 60, now=1000.0, tpm=600, rpm=60) > 0.0     # drained -> must wait
    st.close()


def test_unlimited_still_noop(tmp_path):
    """No caps anywhere = genuinely unlimited: a missing row with no caps supplied stays a no-op
    (returns 0.0) and never creates a bucket."""
    st = _store(tmp_path)
    assert st.rate_try("free", 10_000_000) == 0.0       # missing row, no caps -> unlimited
    assert st.rate_bucket("free") is None               # no bucket was created
    st.ensure_rate_bucket("none", tpm=None, rpm=None)   # row exists but both caps NULL
    assert st.rate_try("none", 10_000_000) == 0.0       # still unlimited
    st.close()


def test_oversized_request_goes_into_debt_not_clamped(tmp_path):
    """An oversized call (need > tpm) is allowed once the bucket is brim-full and drives
    tokens_avail NEGATIVE (honest debt), rather than clamping the deduction and under-counting."""
    st = _store(tmp_path)
    st.ensure_rate_bucket("api", tpm=1000, rpm=100)
    # Brim-full bucket: a 5000-token call is allowed and leaves the bucket ~4000 in debt.
    assert st.rate_try("api", 5000, now=2000.0) == 0.0
    row = st.rate_bucket("api")
    assert row["tokens_avail"] == pytest.approx(-4000.0)   # 1000 - 5000, NOT clamped to 0
    # Now in deep debt: the next call must wait until the debt refills back to brim-full.
    assert st.rate_try("api", 5000, now=2000.0) > 0.0
    st.close()
