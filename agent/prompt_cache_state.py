"""Which side of the prompt-cache clock a session is on, and the tier its window holds.

One judge for the question keep-warm work asks about a session: may anything rewrite its cached prefix
right now? ``cache_state`` answers ``"cold"``, ``"warm"`` or ``"unknown"`` from the shared prompt-cache
clock (``agent/prompt_cache_clock.py``, the only TTL source), and ``cache_tier_s`` gives the window's tier
in seconds.

The host binds both to the context engine as zero-argument callables (``engine.cache_state``,
``engine.cache_tier_s``) in ``agent/conversation_loop.py::_apply_context_engine_selection``, before its
early return, so every engine has them whether or not it serves the structured view. An engine therefore
never imports the clock and never holds the agent; step 4's turn-start callers read this module directly.

``"warm"`` errs toward not rewriting (K2): the stretch between a window's guaranteed end and its estimated
end counts as warm. A window the clock cannot see (none yet, an unreadable store, an ``unknown``
confidence, an assumed window past its estimate, a local endpoint with no estimated end) is ``"unknown"``,
never ``"cold"``, so a caller that only acts on a proven cold cache keeps today's behaviour.
"""

from __future__ import annotations

from typing import Any, Optional

COLD = "cold"
WARM = "warm"
UNKNOWN = "unknown"


def cache_tier_s(agent: Any) -> Optional[int]:
    """The window's tier in seconds (300 on ``5m``, 3600 on ``1h``), or None when no tier is known."""
    from agent.prompt_cache_clock import cache_window
    from agent.prompt_caching import TTL_SECONDS

    window = cache_window(agent)
    if window is None:
        return None
    tier = TTL_SECONDS.get(str(window.tier or ""))
    return int(tier) if tier is not None else None


def cache_state(agent: Any) -> str:
    """``"cold"``, ``"warm"`` or ``"unknown"`` for this session's prompt cache, from the clock's window."""
    from agent.prompt_cache_clock import (
        UNKNOWN as UNKNOWN_CONFIDENCE,
        cache_certainly_cold,
        cache_certainly_warm,
        cache_window,
        prompt_cache_is_cold,
    )

    if prompt_cache_is_cold(agent):
        return COLD
    window = cache_window(agent)
    if window is None or window.confidence == UNKNOWN_CONFIDENCE:
        return UNKNOWN
    if cache_certainly_warm(window):
        return WARM
    if window.estimated_until is not None and not cache_certainly_cold(window):
        return WARM  # the maybe-warm stretch: nothing may rewrite a cache that may still be served
    return UNKNOWN
