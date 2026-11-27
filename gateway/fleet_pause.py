"""The ``fleet-pause`` control verb and the wake it arms.

A seat about to take a planned fleet restart registers itself through this verb (``mark``)
with the reply it is holding. After the restart the gateway wakes exactly the sessions it
marked: ``gateway/run_startup.py`` schedules the resume event for a ``fleet_pause`` mark,
``gateway/run_turn_runner.py`` builds the note from the persisted fields,
``gateway/run_turn_persistence.py`` completes the mark after that turn,
``gateway/run_shutdown.py`` re-stamps the marks before its drain (boot freshness then counts
from the shutdown, not from the seat's own mark) and ``gateway/fleet_pause.py`` itself answers
the verb over the control socket.
"""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger("gateway.session")

FLEET_PAUSE_REASON = "fleet_pause"
NOTE_CAP = 1500
BATCH_CAP = 120
MARK_MAX_AGE_SECS = 8 * 3600
RESUMED_LIST_SECS = 24 * 3600
VERB_VERSION = 1

_RESTART_CUT_NOTE = (
    "A turn of yours was also cut off by the restart: do NOT re-run tool calls "
    "whose results already appear in the history."
)
_MARK_REFUSALS = {"suspended": "suspended", "unknown": "unknown session_key"}


def build_fleet_pause_note(batch: Optional[str], note: Optional[str], *, interrupted: bool) -> str:
    """The wake note for a marked session (``note`` None reads as the empty string)."""
    batch_phrase = f" (registry batch {batch})" if batch else ""
    cut_phrase = f" {_RESTART_CUT_NOTE}" if interrupted else ""
    return (
        f"[System note: You paused new delegations for a fleet restart{batch_phrase}; "
        f"the gateway is now back online. Resume what you held.{cut_phrase} "
        f"Your reply at the pause: {note or ''}]"
    )


async def restamp_marks_for_shutdown(runner) -> None:
    """Re-stamp the fleet-pause marks that are still inside the 8 h cap; expire the rest.

    Runs FIRST in ``_stop_drain_active_work``, before the pre-drain mark. Never raises: a
    shutdown must not break on a store that is missing, wedged, or a test double.
    """
    if getattr(runner, "session_store", None) is None:
        return
    try:
        result = await runner.async_session_store.restamp_fleet_pause_marks(MARK_MAX_AGE_SECS)
    except Exception:
        logger.warning("fleet-pause re-stamp before the shutdown drain failed", exc_info=True)
        return
    if isinstance(result, tuple) and len(result) == 2 and (result[0] or result[1]):
        logger.info(
            "fleet-pause marks before the drain: %s re-stamped, %s expired", result[0], result[1],
        )


def _op_ping(store, params) -> dict:
    return {"ok": True, "verb": "fleet-pause", "version": VERB_VERSION}


def _op_mark(store, params) -> dict:
    session_key = params.get("session_key")
    note = params.get("note")
    batch = params.get("batch")
    if not isinstance(session_key, str) or not session_key or not isinstance(note, str):
        return {"ok": False, "error": "session_key and note"}
    if batch is not None and not isinstance(batch, str):
        return {"ok": False, "error": "batch"}
    outcome = store.mark_fleet_pause(
        session_key, note[:NOTE_CAP], (batch or "")[:BATCH_CAP] or None,
    )
    if outcome == "marked":
        return {
            "ok": True, "session_key": session_key, "marked": True,
            "truncated": len(note) > NOTE_CAP,
        }
    return {"ok": False, "error": _MARK_REFUSALS.get(outcome, "unknown session_key")}


def _op_clear(store, params) -> dict:
    session_key = params.get("session_key")
    if not isinstance(session_key, str) or not session_key:
        return {"ok": False, "error": "session_key"}
    return {"ok": True, "session_key": session_key, "cleared": store.clear_fleet_pause(session_key)}


def _op_list(store, params) -> dict:
    return {"ok": True, "entries": store.fleet_pause_entries(RESUMED_LIST_SECS)}


_VERB_OPS = {"ping": _op_ping, "mark": _op_mark, "clear": _op_clear, "list": _op_list}


def fleet_pause_verb(runner):
    """Build the ``fleet-pause`` handler for *runner*.

    The control socket calls a handler that takes ``params`` with the request's params dict,
    on its own executor thread: this handler is sync, reads ``runner.session_store`` and
    nothing else, and starts no turn, so it never touches the event loop, an adapter or
    ``_running_agents``.
    """

    def handler(params: dict) -> dict:
        op_name = (params or {}).get("op")
        op = _VERB_OPS.get(op_name) if isinstance(op_name, str) else None
        if op is None:
            return {"ok": False, "error": "unknown op"}
        return op(runner.session_store, params or {})

    return handler
