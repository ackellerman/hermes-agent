"""Whether a finished kept child's prompt cache is still warm, priced from its saved clock event.

One judge for the question ``delegate_task(action='continue')`` asks before it resumes a child, and the same one
``action='list'`` renders per kept child. The child's own session is the source: ``sessions.prompt_cache_clock``
holds the last :class:`~agent.prompt_cache_clock.CacheEvent` its route wrote, read here with ``event_from_json``
(F4). From it:

* ``sent_at`` is when the cache's life started — a read refreshes the cache and lifetime counts from the request
  (F8), so the idle age is ``now - sent_at``, never the record's ``stopped_at`` or the session's ``ended_at``.
* ``read_tokens + write_tokens`` is the cached prefix a resume re-writes.
* ``tier`` picks the window (``5m`` -> 270 s, ``1h`` -> 3540 s) and the cache-write rate the tokens are priced at.

A child with no clock event — a route that reports no cache tokens, F4: nothing cached to lose — has no window and
continues as an exempt outcome does. ``delegation.resume_window_seconds`` overrides the tier's window (and ``0`` is
no window) through :func:`agent.subagents.config._resume_window_seconds`.

The prices come from the fork's own table (``agent.usage_pricing.get_pricing_entry``): the child's model is the one
the event was sent on, and a 1 h write is priced at the table's own 1 h rate or, as ``_cache_write_buckets`` does
for every other route, twice the input rate. A route the table does not price renders ``(cost unknown)`` rather
than a made-up number.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Callable, Iterable, Optional

logger = logging.getLogger("agent.subagents.spawn")  # log-record parity with the delegation runtime

#: The three states ``action='list'`` renders (``cache: warm`` / ``cache: cold (~$X to resume)`` / ``cache: none``).
WARM, COLD, NONE = "warm", "cold", "none"

_MILLION = Decimal(1_000_000)
#: Anthropic bills a 1-hour cache write at 2x base input; the table's cache-write rate is the 5-minute tier (the same
#: rule ``agent.usage_pricing._cache_write_buckets`` applies to a recorded 1h write).
_ONE_HOUR_WRITE_MULTIPLIER = Decimal(2)


@dataclass(frozen=True)
class CacheAssessment:
    """One child's cache, as ``continue`` and ``list`` both read it.

    ``state`` is :data:`WARM`, :data:`COLD` or :data:`NONE`. ``idle_seconds`` is the age of the cached prefix
    (None when neither the event nor a fallback could say); ``window_seconds`` the window it was judged against
    (None with no window: nothing cached to lose); ``tokens`` the prefix a resume re-writes and ``cost_usd`` what
    that write costs (None: the route is not priced).
    """

    state: str
    idle_seconds: Optional[int] = None
    window_seconds: Optional[int] = None
    tier: Optional[str] = None
    tokens: int = 0
    cost_usd: Optional[Decimal] = None

    @property
    def cold(self) -> bool:
        return self.state == COLD

    @property
    def no_window(self) -> bool:
        return self.state == NONE

    @property
    def unguarded(self) -> bool:
        """A window of 0 (or none at all): the policy lets this child resume whatever its age."""
        return self.window_seconds is None or self.window_seconds <= 0

    @property
    def undated(self) -> bool:
        """A window applies and a cache exists, but nothing can date it: the caller fails closed on this."""
        return self.state != NONE and not self.unguarded and self.idle_seconds is None


def _token_count(event: Any) -> int:
    """``read + write`` of *event*: the cached prefix the next request would re-write, or 0 when it reported none."""
    total = 0
    for name in ("read_tokens", "write_tokens"):
        value = getattr(event, name, 0)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return 0
        total += int(value)
    return total


def _age(now: float, sent_at: Any) -> Optional[int]:
    """``now - sent_at`` whole seconds, floored at 0; None when *sent_at* is not a usable timestamp."""
    if isinstance(sent_at, bool) or not isinstance(sent_at, (int, float)):
        return None
    return max(0, int(now - float(sent_at)))


def write_rate(route: Any, tier: Optional[str]) -> Optional[Decimal]:
    """The cache-write rate per million tokens for *tier* on the model *route* names, or None when unpriced.

    *route* is the event's ``(provider, base_url, model)``: the child's model as its last request displayed it.
    The 1 h tier takes the table's own 1 h rate when it has one, else twice the input rate (Anthropic's published
    ratio, and what the fork's cost estimator applies to a recorded 1h write); every other tier takes the table's
    cache-write rate.
    """
    parts = tuple(route) if isinstance(route, (tuple, list)) else ()
    if len(parts) != 3:
        return None
    provider, base_url, model = (str(p or "") for p in parts)
    if not model:
        return None
    from agent.usage_pricing import get_pricing_entry
    try:
        entry = get_pricing_entry(model, provider=provider or None, base_url=base_url or None)
    except Exception:  # a catalog lookup is a display nicety: a refusal must not fail on it
        logger.debug("resume cache: no pricing for %s (%s); the cost is unknown", model, provider, exc_info=True)
        return None
    if entry is None:
        return None
    if tier == "1h":
        if entry.cache_write_1h_cost_per_million is not None:
            return entry.cache_write_1h_cost_per_million
        if entry.input_cost_per_million is not None:
            return entry.input_cost_per_million * _ONE_HOUR_WRITE_MULTIPLIER
        return None
    return entry.cache_write_cost_per_million


def window_exempt(record: Optional[dict[str, Any]]) -> bool:
    """Whether the resume window does not apply to this child at all: true exactly when *record* says its run was
    interrupted (``outcome`` ``interrupted`` or ``unknown``).

    The window prices a cold prompt cache against a run that ENDED and then sat idle. A child whose durable record
    says ``interrupted`` (a gateway restart, a parent ``stop``, a kill mid-run) or ``unknown`` (boot recovery and the
    dead-owner reclaim finish a run whose owner process died) never ended on its own terms, so its age says nothing
    about whether its context is stale: it is resumable whatever the age, including when no age can be read. A spec
    with no durable record (in-process only) is not exempt, and neither is a finished run.
    """
    return isinstance(record, dict) and record.get("outcome") in ("interrupted", "unknown")


def assess(event: Any, *, profile: Optional[str] = None, now: float = 0.0,
           idle_fallback: Optional[Callable[[], Optional[float]]] = None, exempt: bool = False) -> CacheAssessment:
    """Judge one finished child's cache from its saved clock *event*.

    No event, or one that reported no cache tokens: :data:`NONE` — nothing cached to lose, so no window. A window
    of 0 (``delegation.resume_window_seconds``) or an age inside it: :data:`WARM`. Past it: :data:`COLD`, priced.
    An age neither the event nor *idle_fallback* can give leaves ``idle_seconds`` None with the state :data:`WARM`
    (nothing is proven cold, F4/K2): the caller fails closed on that None — :attr:`CacheAssessment.undated` — so a
    cache nobody can date is never resumed as if it were warm. *exempt* is :func:`window_exempt`'s answer for the
    child (an interrupted run): the window does not apply, so nothing refuses and the state is :data:`WARM`.
    """
    tier = getattr(event, "tier", None) if event is not None else None
    tokens = _token_count(event) if event is not None else 0
    if not tokens:
        return CacheAssessment(NONE, tier=tier)
    idle = _age(now, getattr(event, "sent_at", None))
    if idle is None and idle_fallback is not None:
        fallback = idle_fallback()
        idle = max(0, int(fallback)) if isinstance(fallback, (int, float)) and not isinstance(fallback, bool) else None
    from agent.subagents.config import _resume_window_seconds
    window = _resume_window_seconds(profile, tier=tier)
    if exempt:
        return CacheAssessment(WARM, idle, window, tier, tokens)
    if window <= 0:
        return CacheAssessment(WARM, idle, window, tier, tokens)
    if idle is None or idle <= window:
        return CacheAssessment(WARM, idle, window, tier, tokens)
    rate = write_rate(getattr(event, "route", None), tier)
    cost = Decimal(tokens) * rate / _MILLION if rate is not None else None
    return CacheAssessment(COLD, idle, window, tier, tokens, cost)


def cost_label(cost: Optional[Decimal]) -> str:
    """The parenthetical both surfaces use for the write's price: ``~$0.50``, ``~$<0.0001``, or ``cost unknown``."""
    if cost is None:
        return "cost unknown"
    from agent.usage_pricing import format_cost_label
    label = format_cost_label(cost)
    return label if label.startswith("~$") else f"~{label}"  # format_cost_label drops the tilde only at exactly zero


def refusal_line(sid: str, profile: Optional[str], assessment: CacheAssessment) -> str:
    """The one line a continue past the window returns instead of running the child."""
    return (f"Subagent '{sid}' (profile {profile or 'unknown'}) was idle {(assessment.idle_seconds or 0) // 60} min, "
            f"past its {(assessment.window_seconds or 0) // 60} min window: its prompt cache is cold; continuing "
            f"re-writes about {assessment.tokens} tokens ({cost_label(assessment.cost_usd)}). Call continue again "
            "with cold_ok=true to proceed.")


def no_age_line(sid: str, profile: Optional[str], window: int) -> str:
    """The fail-closed refusal: a window is set, a clock event says a cache exists, and no age can be read."""
    return (f"Subagent '{sid}' (profile {profile or 'unknown'}) has no recorded idle age, so its {window // 60} min "
            "resume window cannot be checked: its prompt cache may be cold. Spawn a fresh task instead, with a "
            "package of what it needs.")


def list_label(assessment: CacheAssessment) -> str:
    """The ``cache`` value ``action='list'`` renders for this assessment.

    An undated cache (a saved event with no usable send time) is not called cold — nothing proves it cold (K2) —
    so the listing renders it ``warm``. ``continue`` is where the fail-closed refusal for exactly that shape lives
    (:attr:`CacheAssessment.undated`): a cache it cannot date is never resumed as if it were warm.
    """
    if assessment.cold:
        return f"cold ({cost_label(assessment.cost_usd)} to resume)"
    return assessment.state


def _session_clock(store: Any, session_id: str) -> Any:
    """The session's saved clock event from an open store handle, or None (never raises: a listing/continue must
    not fail on a store that cannot answer)."""
    from agent.prompt_cache_clock import event_from_json
    try:
        row = store.usage.prompt_cache_clock(session_id)
    except Exception:
        logger.debug("resume cache: clock read failed for %s", session_id, exc_info=True)
        return None
    raw = row.get("clock") if isinstance(row, dict) else getattr(row, "clock", None)
    return event_from_json(raw)


def saved_clocks(parent_agent: Any, session_ids: Iterable[str]) -> dict[str, Any]:
    """``{session_id: CacheEvent or None}`` for the child sessions named, read through ONE store handle.

    The parent's own ``_session_db`` names the profile scope (``store_scope_of``); the read goes through the
    storage interface (``open_persistence``), because the deprecated shim carries no clock reader.
    """
    ids = [s for s in dict.fromkeys(session_ids) if isinstance(s, str) and s]
    out: dict[str, Any] = {s: None for s in ids}
    if not ids:
        return out
    try:
        from persistence_assembly import open_persistence
        from agent.subagents.resumable import store_scope_of
        scope = store_scope_of(getattr(parent_agent, "_session_db", None))
        if scope is None:
            return out
        with open_persistence(scope) as store:
            for session_id in ids:
                out[session_id] = _session_clock(store, session_id)
    except Exception:  # an unopenable store reads as "no clock": a continue still runs, a listing shows none
        logger.debug("resume cache: store unreadable; no clock event", exc_info=True)
    return out


def read_clock(parent_agent: Any, session_id: Any) -> Any:
    """One child session's saved clock event, or None."""
    if not isinstance(session_id, str) or not session_id:
        return None
    return saved_clocks(parent_agent, [session_id]).get(session_id)
