"""CostGuard — backend selection under the human's cost policy.

`choose_backend` is the single safety choke point: it honors the kill-switch, the
active-backend lock (the human pinning ONE backend), per-backend enable flags and
caps, capability (write roles need a write-capable backend), and a cheap/local-first
preference. The precise cap enforcement happens in `Store.reserve` (transactional);
this just filters out anything obviously ineligible before we bother spending.
"""
from __future__ import annotations

from .backends.base import Role
from .backends.registry import Registry
from .store import Store

# Cheap/local first; premium last. Stub is preferred only when nothing real is up.
READ_PREFERENCE = ["local", "agy", "codex", "claude_code", "stub"]
WRITE_PREFERENCE = ["claude_code", "stub"]


def is_blocked(store: Store) -> str | None:
    """Return a reason string if the loop must NOT dispatch, else None."""
    if (store.get_config("kill_switch", "off") or "off").lower() == "on":
        return "kill-switch is ON"
    gcap = float(store.get_config("global_cap_usd", "0") or 0)
    if gcap > 0 and store.total_spent_usd() >= gcap:
        return f"global spend ceiling ${gcap:.2f} reached"
    return None


def _at_cap(store: Store, bs) -> bool:
    if bs["cap_jobs"] is not None and bs["used_jobs"] >= int(bs["cap_jobs"]):
        return True
    if bs["cap_usd"] is not None and bs["spent_usd"] >= float(bs["cap_usd"]) - 1e-12:
        return True
    return False


def choose_backend(store: Store, registry: Registry, role: Role, *,
                   needs_write: bool = False, forced: str | None = None,
                   avoid: str | set[str] | None = None) -> str | None:
    lock = (store.get_config("active_backend_lock", "") or "").strip()
    consider = [forced] if forced else ([lock] if lock else registry.names())

    eligible: list[str] = []
    for name in consider:
        b = registry.get(name)
        if b is None:
            continue
        bs = store.backend_row(name)
        if bs is None or not bs["enabled"]:
            continue
        if needs_write and not b.can_write:
            continue
        if _at_cap(store, bs):
            continue
        if not b.is_available():
            continue
        eligible.append(name)

    if forced:
        return forced if forced in eligible else None
    if lock:
        return lock if lock in eligible else None

    # drop avoided backend(s) — keep a reviewer independent of the builder (and, for
    # a cross-agent audit, the first critic too). Never strip the set to empty.
    if avoid:
        avoid_set = {avoid} if isinstance(avoid, str) else set(avoid)
        keep = [n for n in eligible if n not in avoid_set]
        if keep:
            eligible = keep

    pref = WRITE_PREFERENCE if needs_write else READ_PREFERENCE
    for name in pref:
        if name in eligible:
            return name
    if not eligible:
        return None
    # No built-in preference matched (custom API providers): pick the cheapest by
    # output price so free/local and low-cost providers win over premium ones.
    return min(eligible, key=lambda n: registry.get(n).usd_per_1k_out)
