"""SessionStore explicit suspension, crash-recovery markers, pruning and shared clock/id helpers."""

from __future__ import annotations

import logging
import os
import time
import uuid
from datetime import datetime, timedelta, timezone, UTC
from typing import TYPE_CHECKING, Any, Optional

from gateway.session_persistence import _apply_to_held_row, _held_row_entry
from gateway.session_routing_state import SessionStoreHost
from persistence.conversation.sessions import parse_model_config
from session_rules.session_ids import new_session_id

from gateway.fleet_pause import FLEET_PAUSE_REASON

if TYPE_CHECKING:
    from gateway.session import SessionEntry, SessionSource

# Log-record parity with the origin module.
logger = logging.getLogger("gateway.session")


def _now() -> datetime:
    """Return the current local time."""
    return datetime.now()


def _new_session_id(now: datetime) -> str:
    return new_session_id(now, hex_len=8)


def _iso(dt: Optional[datetime]) -> Optional[str]:
    return dt.isoformat() if dt else None


def _parse_iso(value) -> Optional[datetime]:
    """``datetime.fromisoformat`` that returns None for empty/malformed input."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


# Auto-continue freshness window (1 hour) after the ``resume_pending`` mark; ``gateway/run.py``
# bridges config.yaml ``agent.gateway_auto_continue_freshness`` into the env var at startup.
_AUTO_CONTINUE_FRESHNESS_SECS_DEFAULT = 60 * 60


# Set on a delegate subagent's row a user explicitly switched a chat onto (``/resume <child> --all``,
# handoff). ``_delegate_from`` stays: it is lineage (compression continuations, the running worker's
# publish check), not a routing flag; this marker alone tells the route guard the user chose the row.
CHAT_ADOPTED_MARKER = "_chat_adopted"


def is_delegate_child_row(row: dict) -> bool:
    """A subagent's row no chat owns: never a chat's route or topic-binding target, and an explicit switch
    onto one adopts it. Marked by ``_delegate_from``, or created by a subagent (``created_source`` survives
    the peer stamp that relabels ``source``). A ``chat_owned`` row stays routable (peer recovery's
    ``_DELEGATE_CHILD_EXCLUSION_SQL`` applies the same rule, except to a ``false`` / ``null`` marker)."""
    config = parse_model_config(row.get("model_config"))
    return (bool(config.get("_delegate_from")) or row.get("created_source") == "subagent") and not chat_owned(config)


def chat_owned(config: dict) -> bool:
    """A /new continuation, or a row the user switched a chat onto: the chat's own conversation."""
    return "_reset_from" in config or bool(config.get(CHAT_ADOPTED_MARKER))


def auto_continue_freshness_window() -> float:
    """Resume-scheduler freshness window; stale automation never discards the transcript."""
    raw = os.environ.get("HERMES_AUTO_CONTINUE_FRESHNESS")
    try:
        return float(raw) if raw else float(_AUTO_CONTINUE_FRESHNESS_SECS_DEFAULT)
    except (TypeError, ValueError):
        return float(_AUTO_CONTINUE_FRESHNESS_SECS_DEFAULT)


class SessionLifecycleMixin(SessionStoreHost):
    """SessionStore explicit boundaries and crash-recovery markers."""

    def _is_session_ended_in_db(self, session_id: str, session_key: Optional[str] = None) -> bool:
        """True iff state.db says the session is gone: ended (non-null end_reason), hard-deleted
        (no row in a readable owning DB), or a delegate subagent's row (never a chat's route). No DB or a DB error -> False (same failure mode as
        ``_prune_stale_sessions_locked``). Lets routing self-heal a session finalized or deleted
        while the gateway stays alive. Store resolved from the owning profile.

        Used by ``get_or_create_session`` to self-heal at routing time: ``_prune_stale_sessions_locked``
        only runs at startup, so a session ended in the DB while the gateway stays alive (any path that
        finalizes the row without clearing sessions.json) would otherwise be reused as a live routing key
        and silently swallow every subsequent message until the next restart (#54878 — the live-gateway
        variant of #52804/FM9). A hard delete is the same shape one step further: the row is GONE, not
        merely ended, and reusing the route makes run_agent's INSERT OR IGNORE resurrect the deleted
        session with its old id (#42422) — so a missing row is treated exactly like an ended one. DB
        errors are non-fatal — never block routing on a failed lookup.
        The store is resolved from the row's owning profile rather than the ambient scope: an unscoped
        background writer keeps its own copy of the same session, and comparing against that copy reports a
        live session as ended (#66887).

        Pass *session_key* when the owning key is known but the id may have left the routing index:
        after the self-heal re-homes the key, the id has no owner and would resolve to the launch
        store, which never holds a routed profile's rows (#118862).
        """
        with self._lock:
            if session_id in self._rows_pending:
                # A route transition published this id and has not inserted/reopened its row yet
                # (a /new racing a turn that resolves the route as it finishes): healing it here
                # would hand the route back to the conversation the user just left.
                return False
        answered, row = self._owned_row(session_id, session_key)
        if not answered:
            return False
        # A delegate subagent's row is never a chat's conversation: a route left naming one (written while
        # the subagent captured the thread, #138210) is stale, so recovery hands the chat back to its owner.
        return row is None or row.end_reason is not None or is_delegate_child_row(row.as_session_row())

    def _is_delegate_child_in_db(self, session_id: str, session_key: Optional[str] = None) -> bool:
        """True when *session_id*'s row exists and is a subagent's row no chat owns (``is_delegate_child_row``).
        No DB, a DB error or a missing row -> False."""
        answered, row = self._owned_row(session_id, session_key)
        return answered and row is not None and is_delegate_child_row(row.as_session_row())

    def _owned_row(self, session_id: str, session_key: Optional[str]):
        """``(True, row)`` once the owning profile's store answered (``row`` None = hard-deleted), else
        ``(False, None)`` (no store, no id, or a DB error)."""
        store = self._persistence_for_key(session_key) if session_key else self._persistence_for_session_id(session_id)
        if not store or not session_id:
            return False, None
        try:
            return True, store.sessions.get(session_id)
        except Exception:  # never block routing on a failed lookup
            logger.debug("Route row lookup failed for %s", session_id, exc_info=True)
            return False, None

    def _local_receipt_target(self, entry: Optional[SessionEntry]) -> Optional[str]:
        """The physical target the authority's receipt names for *entry*'s local route, else None
        (not a local route, no receipt, or the receipt belongs to another route).

        Such a route moves only through the authority (compression and reset advance the receipt
        and the route in one transaction), and its first admitted turn reopens a stamped row
        (``reopen_local_session``). A row stamped ended (a viewer's ``ws_orphan_reap``) is
        therefore never a stale route: dropping it minted a replacement id the authority refuses
        (``admission_conflict``) and stranded the conversation (#140642)."""
        origin = getattr(entry, "origin", None)
        if origin is None or getattr(origin, "platform", None) is None or origin.platform.value != "local":
            return None
        store = self._persistence_for_key(entry.session_key)
        if store is None:
            return None
        from persistence.core.errors import STORE_FAILURES, AuthorityRefusal
        try:
            receipt = store.bindings.receipt(str(origin.chat_id))
            if receipt.route != entry.session_key:
                return None
            return str(receipt.entry["session_id"]) or None
        except (AuthorityRefusal, *STORE_FAILURES, KeyError, TypeError, AttributeError):
            return None

    def _api_bound(self, entry: Optional[SessionEntry]) -> bool:
        """*entry*'s API route is the one its binding receipt names (``bind_api_session``). Like a
        local receipt route it moves only through the authority, and its next admitted turn reopens a
        stamped row (``reopen_api_session``): replacing it forked the caller's conversation onto a
        minted id every later run on it refused (``admission_conflict``)."""
        origin = getattr(entry, "origin", None)
        if origin is None or getattr(origin, "platform", None) is None or origin.platform.value != "api_server":
            return False
        store = self._persistence_for_key(entry.session_key)
        if store is None:
            return False
        from persistence.core.errors import STORE_FAILURES
        try:
            binding = store.bindings.api_binding(str(origin.chat_id))
            return binding is not None and binding.entry["session_key"] == entry.session_key
        except (*STORE_FAILURES, ValueError, KeyError, TypeError):
            return False

    def _route_reset_reason(self, entry: SessionEntry) -> Optional[str]:
        """Only explicit suspension replaces a routed conversation; time never does."""
        return "suspended" if entry.suspended else None

    def _update_entry(self, session_key: str, mutate) -> bool:
        """Apply ``mutate(entry)`` under ``_lock`` and full-save outside ``_lock``; False when the
        entry is missing or *mutate* returned False (nothing to persist)."""
        self._ensure_loaded()
        with self._lock:
            entry = self._entries.get(session_key)
            if entry is None or mutate(entry) is False:
                return False
            save = None if self._state.awaits_db_reconcile else self._routing_save_locked()
        if save is None:
            # Reconcile a recovered state.db off-lock first, so the full write keeps DB-only routes.
            self._ensure_loaded()
            with self._lock:
                save = self._routing_save_locked()
        self._persist_routing_data(*save)
        return True

    def _update_entry_metadata(self, session_key: str, mutate) -> bool:
        """``_update_entry`` that saves only the key's current row after releasing ``_lock``, as
        ``update_session`` does; that row save leaves the sessions.json mirror as it was, while its
        full-rewrite fallback (no state.db, failed upsert) can refresh it. A failed save raises. If a
        reset replaced the entry before the save, the replacement's row is saved; if the key is
        gone, nothing is."""
        self._ensure_loaded()
        with self._lock:
            entry = self._entries.get(session_key)
            if entry is None or mutate(entry) is False:
                return False
        self._save_entry(session_key)
        return True

    def _update_all_entries_locked(self, mutate) -> int:
        """Apply ``mutate(entry) -> bool`` to every entry under ``_lock``; save once, after
        releasing it, if any returned True. Returns the count that did."""
        self._ensure_loaded()
        with self._lock:
            changed = sum(1 for entry in self._entries.values() if mutate(entry))
            held = self._unparsed_routes
            for key, data in list(held.items()):  # a held row gets the verdict now, on disk too
                updated = _apply_to_held_row(data, mutate)
                if updated is not None:
                    held[key], changed = updated, changed + 1
            save = self._routing_save_locked() if changed else None
        if save is not None:
            self._persist_routing_data(*save)
            self._ensure_loaded()  # a fallback-only load reconciles now: state.db takes the verdict too
        return changed

    def suspend_session(self, session_key: str) -> bool:
        """Mark a session suspended so it auto-resets on next access (/stop). True if it existed.

        Used by ``/stop`` to prevent stuck sessions from being resumed after a gateway restart (#7536).
        """
        return self._update_entry(session_key, lambda e: setattr(e, "suspended", True))

    def _persist_turn_marker(
        self, session_key: str, token: Optional[str], started_at: Optional[datetime],
        *, expected_token: Optional[str] = None,
    ) -> bool:
        """Persist the active-turn pair outside ``_lock`` BEFORE publishing it in memory."""
        def _prepare(entry: SessionEntry):
            if expected_token is not None and entry.active_turn_token != expected_token:
                return ("abort", None, None)
            candidate = entry.to_dict()
            candidate["active_turn_token"] = token
            candidate["active_turn_started_at"] = _iso(started_at)
            touched = _now() if started_at is not None else None
            if touched is not None:
                # Keeps the legacy 120s startup heuristic working for an older binary during a
                # rolling downgrade/upgrade window.
                candidate["updated_at"] = touched.isoformat()
            return ("write", candidate, touched)

        def _publish(current: SessionEntry, touched: Optional[datetime]) -> bool:
            if expected_token is not None and current.active_turn_token != expected_token:
                return False
            current.active_turn_token = token
            current.active_turn_started_at = started_at
            if touched is not None:
                current.updated_at = touched
            return True

        return self._persist_entry_candidate(session_key, _prepare, _publish)

    def mark_turn_active(self, session_key: str) -> Optional[str]:
        """Persist exact ownership of the running agent turn; returns the opaque token for
        :meth:`clear_turn_active`. Re-marking replaces the previous token so a stale asynchronous
        unwind cannot clear a newer turn."""
        token = uuid.uuid4().hex
        # Aware UTC, unlike the local wall clock elsewhere: the next process compares it with
        # epoch transcript timestamps and may run in another zone (DST, container vs unit TZ).
        return token if self._persist_turn_marker(session_key, token, datetime.now(UTC)) else None

    def clear_turn_active(self, session_key: str, token: str) -> bool:
        """Compare-and-swap clear an active-turn marker; ``False`` when the entry disappeared or a
        newer turn owns it."""
        return self._persist_turn_marker(session_key, None, None, expected_token=token)

    def recover_interrupted_turns(self, max_age_seconds: int = 60 * 60) -> int:
        """Promote crash-left turn markers into ``resume_pending`` (unclean startup only).
        Old/invalid markers are cleared without resuming; suspended sessions are never re-armed.
        Returns the number of newly promoted sessions."""
        now, epoch_now = _now(), time.time()
        promoted = 0

        def _promote(entry: SessionEntry) -> bool:
            nonlocal promoted
            if not entry.active_turn_token:
                return False
            started_at = entry.active_turn_started_at
            # Epoch arithmetic: a pre-upgrade naive marker reads as local time, an aware one exactly.
            marker_is_stale = started_at is None or (
                max_age_seconds > 0 and epoch_now - started_at.timestamp() > max_age_seconds
            )
            if not marker_is_stale and not entry.suspended:
                if entry.resume_pending:
                    # A drain-timeout marker is more specific; keep it.
                    if entry.last_resume_marked_at is None:
                        entry.last_resume_marked_at = now
                    if entry.resume_reason == FLEET_PAUSE_REASON:
                        # The interrupted turn is re-run by the flagged resume turn: say so in
                        # the note, and keep the seat's own mark (reason, note, stamps).
                        entry.fleet_pause_interrupted = True
                else:
                    entry.resume_pending = True
                    entry.resume_reason = "restart_interrupted"
                    entry.last_resume_marked_at = now  # freshness starts at discovery
                    promoted += 1
            entry.active_turn_token = None
            entry.active_turn_started_at = None
            return True

        self._update_all_entries_locked(_promote)
        return promoted

    def discard_active_turn_markers(self) -> int:
        """Clear orphan turn markers after a verified clean shutdown."""
        def _discard(entry: SessionEntry) -> bool:
            if not entry.active_turn_token and entry.active_turn_started_at is None:
                return False
            entry.active_turn_token = None
            entry.active_turn_started_at = None
            return True
        return self._update_all_entries_locked(_discard)

    def _update_fleet_pause_entry(self, session_key: str, mutate) -> bool:
        """``_update_entry_metadata`` for the resume/fleet-pause fields: they are metadata (the
        key -> session_id mapping never changes), so the row save runs after ``_lock`` is
        released, as no storage I/O may run under it (``persistence/core/io_guard.py``). The
        index is loaded first through ``_ensure_loaded``: a never-read store would otherwise
        read state.db inside the mutation's critical section."""
        self._ensure_loaded()
        return self._update_entry_metadata(session_key, mutate)

    def _clear_resume_fields_locked(self, entry: SessionEntry) -> None:
        """Reset every resume/fleet-pause field of *entry*; the caller holds ``_lock``.

        Lock-free on purpose: ``SessionStore._lock`` is a plain ``threading.Lock``, so the
        public methods below call this instead of each other. ``fleet_pause_resumed_at`` is
        NOT reset here: it records the completion of a fleet-pause resume and outlives the mark.
        """
        entry.resume_pending = False
        entry.resume_reason = None
        entry.last_resume_marked_at = None
        entry.resume_note = None
        entry.fleet_pause_batch = None
        entry.fleet_pause_marked_at = None
        entry.fleet_pause_interrupted = False

    def mark_resume_pending(self, session_key: str, reason: str = "restart_timeout") -> bool:
        """Mark a session resumable after a restart interruption (keeps the session_id/transcript,
        unlike ``suspend_session``). True if marked; a ``fleet_pause`` mark keeps its own reason,
        note, batch and stamps and only gains ``fleet_pause_interrupted``."""
        def _apply(entry: SessionEntry):
            if entry.suspended:  # never override an explicit ``suspended`` (hard forced-wipe)
                return False
            if entry.resume_pending and entry.resume_reason == FLEET_PAUSE_REASON \
                    and reason != FLEET_PAUSE_REASON:
                entry.fleet_pause_interrupted = True
                return True
            entry.resume_pending = True
            entry.resume_reason = reason
            entry.last_resume_marked_at = _now()
        return self._update_entry(session_key, _apply)

    def mark_fleet_pause(self, session_key: str, note: str, batch: Optional[str]) -> str:
        """Register the seat's fleet-pause mark (the verb's ``mark``).

        Returns ``"marked"``, ``"unknown"`` (no such entry) or ``"suspended"``. The mark keeps
        the session resumable until the flagged resume turn, ``clear_fleet_pause`` or the 8 h
        cap removes it; ``fleet_pause_marked_at`` is the cap's clock and is never re-stamped.
        """
        now = _now()
        status = "unknown"

        def _apply(entry: SessionEntry):
            nonlocal status
            if entry.suspended:
                status = "suspended"
                return False
            entry.resume_pending = True
            entry.resume_reason = FLEET_PAUSE_REASON
            entry.resume_note = note
            entry.fleet_pause_batch = batch
            entry.last_resume_marked_at = now
            entry.fleet_pause_marked_at = now
            entry.fleet_pause_interrupted = False
            entry.fleet_pause_resumed_at = None
            status = "marked"
        self._update_fleet_pause_entry(session_key, _apply)
        return status

    def clear_resume_pending(self, session_key: str, *, fleet_pause: bool = False) -> bool:
        """Clear the resume-pending flag after a successful resumed turn; True if cleared.

        On a ``fleet_pause`` mark and without ``fleet_pause=True`` the mark is KEPT (only the
        seat's flag that a turn of it was cut off goes False: the finish of any turn means that
        turn is no longer interrupted) and the call returns False. ``fleet_pause=True`` is the
        public way to clear a ``fleet_pause`` mark, so no caller drops the seat's registration
        by finishing an unrelated turn.
        """
        def _prepare(entry: SessionEntry):
            if not entry.resume_pending:
                return ("abort", None, None)
            # Save first (off-lock via _persist_entry_candidate). Clearing in memory before a save
            # that fails would let a retry see the flag as cleared and send, while the next boot
            # loads it as still set.
            candidate = entry.to_dict()
            if entry.resume_reason == FLEET_PAUSE_REASON and not fleet_pause:
                # The mark is kept, but the flag must still reach disk; the caller is told
                # "not cleared".
                candidate.update(fleet_pause_interrupted=False)
                return ("write", candidate, "keep")
            candidate.update(
                resume_pending=False, resume_reason=None, last_resume_marked_at=None,
                resume_note=None, fleet_pause_batch=None, fleet_pause_marked_at=None,
                fleet_pause_interrupted=False,
            )
            return ("write", candidate, "clear")

        def _publish(current: SessionEntry, action: Any) -> bool:
            if not current.resume_pending:
                return False
            if action == "keep":
                current.fleet_pause_interrupted = False
                return False
            self._clear_resume_fields_locked(current)
            return True

        return self._persist_entry_candidate(session_key, _prepare, _publish)

    def complete_fleet_pause_resume(self, session_key: str, turn_started_at: float) -> bool:
        """Clear a fleet-pause mark when the turn that resumed it finished.

        ``turn_started_at`` is the turn's epoch start: a mark set AFTER the turn started (the
        seat re-registered during its own resume turn) describes newer work than that turn, so
        it is kept and the call returns False. True when the mark was removed.
        """
        def _apply(entry: SessionEntry):
            if not entry.resume_pending or entry.resume_reason != FLEET_PAUSE_REASON:
                return False
            marked_at = entry.fleet_pause_marked_at
            if marked_at is not None and marked_at.timestamp() > turn_started_at:
                return False
            self._clear_resume_fields_locked(entry)
            entry.fleet_pause_resumed_at = _now()
        return self._update_fleet_pause_entry(session_key, _apply)

    def clear_fleet_pause(self, session_key: str) -> bool:
        """Remove a ``fleet_pause`` mark (the verb's ``clear``); True only if one was removed."""
        def _apply(entry: SessionEntry):
            if not entry.resume_pending or entry.resume_reason != FLEET_PAUSE_REASON:
                return False
            self._clear_resume_fields_locked(entry)
        return self._update_fleet_pause_entry(session_key, _apply)

    def restamp_fleet_pause_marks(self, max_age_secs) -> tuple[int, int]:
        """Re-stamp every ``fleet_pause`` mark younger than *max_age_secs*, expire the rest.

        Counts the 8 h cap from ``fleet_pause_marked_at`` (the seat's own registration) and
        only moves ``last_resume_marked_at``, so boot freshness counts from this shutdown while
        a resume that keeps failing still stops being retried 8 h after the mark. Returns
        ``(restamped, expired)``.
        """
        now = _now()
        restamped = 0
        expired = 0
        def _apply(entry: SessionEntry) -> bool:
            nonlocal restamped, expired
            if not entry.resume_pending or entry.resume_reason != FLEET_PAUSE_REASON:
                return False
            marked_at = entry.fleet_pause_marked_at
            if marked_at is not None and now.timestamp() - marked_at.timestamp() <= max_age_secs:
                entry.last_resume_marked_at = now
                restamped += 1
            else:
                self._clear_resume_fields_locked(entry)
                expired += 1
            return True
        # The whole-index path the turn-marker recovery uses: one save, and a held route (its
        # platform not registered yet) gets the same verdict on disk.
        self._update_all_entries_locked(_apply)
        return restamped, expired

    def fleet_pause_entries(self, resumed_within_secs) -> list[dict]:
        """The verb's ``list`` rows, sorted by session key.

        A live mark reads ``{"session_key", "marked": True, "resumed_at": None}``; an unmarked
        entry whose ``fleet_pause_resumed_at`` is within *resumed_within_secs* reads
        ``{"session_key", "marked": False, "resumed_at": <epoch float>}``.
        """
        now_ts = _now().timestamp()
        rows: list[dict] = []
        self._ensure_loaded()  # the load reads state.db: never inside the critical section below
        with self._lock:
            for session_key, entry in sorted(self._entries.items()):
                if entry.resume_pending and entry.resume_reason == FLEET_PAUSE_REASON:
                    rows.append({"session_key": session_key, "marked": True, "resumed_at": None})
                elif not entry.resume_pending and entry.fleet_pause_resumed_at is not None \
                        and now_ts - entry.fleet_pause_resumed_at.timestamp() <= resumed_within_secs:
                    rows.append({
                        "session_key": session_key, "marked": False,
                        "resumed_at": entry.fleet_pause_resumed_at.timestamp(),
                    })
        return rows

    def prune_old_entries(self, max_age_days: int) -> int:
        """Drop routing entries idle (by ``updated_at``) for more than max_age_days; suspended
        entries and entries with active background processes are kept. Only the key -> session_id
        mapping is dropped (the transcript stays). ``max_age_days <= 0`` disables. Returns count."""
        if max_age_days is None or max_age_days <= 0:
            return 0
        cutoff = _now() - timedelta(days=max_age_days)
        def _idle(key: str, entry: SessionEntry) -> bool:
            # The callback is keyed by session_key, NOT session_id.
            return (not entry.suspended and entry.updated_at < cutoff
                    and not self._has_active_processes_safe(key, context="prune"))

        self._ensure_loaded()
        with self._lock:
            held = self._unparsed_routes
            removed_keys = [key for key, entry in list(self._entries.items()) if _idle(entry.session_key, entry)]
            # A held route (platform not registered yet) expires on the same clock, or it outlives every peer.
            removed_keys += [key for key, data in held.items()
                             if key not in self._entries and _idle(key, _held_row_entry(data))]
            self._state.drop_routes_locked(removed_keys)
            save = self._routing_save_locked() if removed_keys else None
        if save is not None:
            self._persist_routing_data(*save)
            self._ensure_loaded()  # a fallback-only load reconciles now: state.db drops the routes too
        if removed_keys:
            logger.info("SessionStore pruned %d entries older than %d days",
                        len(removed_keys), max_age_days)
        return len(removed_keys)
