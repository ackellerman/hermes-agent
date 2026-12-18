"""delegate_task(action='continue'): run a FINISHED child again on its own conversation.

The child is rebuilt from what its registry record retained when it finished (``_resume_spec``: route incl. profile
home, toolsets, the goal/context its system prompt came from, model, session id, and the provider and endpoint it ran
on, which the rebuild must resolve to again), its history is loaded from its saved transcript, and ``message`` is its
next user turn. It keeps its subagent_id AND its session id (the transcript
appends, like ``--resume``), and runs as a new one-task call through the normal delegate_task dispatch, so delivery,
the stale monitor and restart recovery are the spawn path's. After a restart or crash the registry is empty and the
durable record (``resumable``) is the source: the route is re-resolved from the task's own routing
request and must land on the same endpoint. Either way the child resumes in the cwd and worktree it stopped in.
A continue is a normal dispatch: closed-chat refusal, capacity, depth and the spawn pause all apply."""

from __future__ import annotations

import contextlib
import logging
import time
from pathlib import Path
from typing import Any, Iterator, Optional

from agent.subagents import config as delegate_tool_config
from agent.subagents.config import _get_max_concurrent_children, _get_max_spawn_depth
from tools.delegate_resume_cache import window_exempt as _window_exempt
from tools.registry import tool_error

logger = logging.getLogger("agent.subagents.spawn")  # log-record parity with the origin module

_NOT_FOUND = (
    "No finished subagent '{sid}' in this conversation's spawn tree can be continued (unknown id, not yours, or no "
    "longer retained). Spawn a new task instead."
)


def _claim_resume(sid: str, parent_agent: Any) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Take the finished child's resume spec out of its record, so a second continue can never run the same
    conversation twice at once (the attribution stub stays). ``(spec, None)`` or ``(None, error)``."""
    from agent.subagents.registry import (
        _active_subagents, _active_subagents_lock, _owns_subagent_record, _recent_subagents,
    )
    with _active_subagents_lock:
        live, record = _active_subagents.get(sid), _recent_subagents.get(sid)
    if live is not None and _owns_subagent_record(live, parent_agent):
        return None, f"Subagent '{sid}' is still running: use action='steer' to send it this message."
    if record is None or not _owns_subagent_record(record, parent_agent):
        return None, _NOT_FOUND.format(sid=sid)
    with _active_subagents_lock:
        if _recent_subagents.get(sid) is not record:
            return None, _NOT_FOUND.format(sid=sid)
        if record.get("state") != "resumable":
            return None, (f"Subagent '{sid}' is still stopping: its previous run has not exited yet. "
                          "Try again shortly; if this persists, spawn a new task.")
        spec = record.pop("resume", None)
    return (spec, None) if spec else (None, _NOT_FOUND.format(sid=sid))


def _release_resume(sid: str, spec: dict[str, Any]) -> None:
    """Hand an unused spec back (the continue was refused before anything ran)."""
    from agent.subagents.registry import _active_subagents_lock, _recent_subagents
    with _active_subagents_lock:
        record = _recent_subagents.get(sid)
        if record is not None:
            record.setdefault("resume", spec)


@contextlib.contextmanager
def _transcript_store(parent_agent: Any) -> Iterator[Any]:
    """A handle on the store the parent's children write to (``_open_child_session_db``), or None. Never the
    parent's own object: a gateway parent holds an async wrapper whose methods are coroutines."""
    from persistence_assembly import open_persistence
    from agent.subagents.resumable import store_scope_of
    scope = store_scope_of(getattr(parent_agent, "_session_db", None))
    if scope is None:
        yield None
        return
    with open_persistence(scope) as store:
        yield store


def _conversation(store: Any, session_id: str) -> list[dict[str, Any]]:
    """The child's saved transcript as the conversation its next turn replays (a user;user wedge healed)."""
    from persistence.conversation.messages import ConversationRequest
    return [m.as_openai_message() for m in store.messages.read_conversation(
        session_id, ConversationRequest(repair_alternation=True))]


def _refusal(parent_agent: Any) -> Optional[str]:
    from agent.oneshot_footprint import agent_is_oneshot
    from agent.runtime_session_store import RuntimeSessionStore, is_worker_process
    from agent.subagents.registry import is_spawn_paused
    if agent_is_oneshot(parent_agent):
        # The same frozen fact that strips live control from its schema: its children are joined inside the call.
        return "action='continue' is unavailable in one-shot sessions. Spawn a new task instead."
    if is_worker_process() or isinstance(getattr(parent_agent, "_session_db", None), RuntimeSessionStore):
        # A managed worker reserves every child's row through its owner; resuming one is not supported there.
        return "action='continue' is unavailable in managed worker sessions. Spawn a new task instead."
    if is_spawn_paused():
        return ("Delegation spawning is paused. Clear the pause via the TUI (`p` in /agents) or the "
                "`delegation.pause` RPC before retrying.")
    depth, max_spawn = getattr(parent_agent, "_delegate_depth", 0), _get_max_spawn_depth()
    if isinstance(depth, int) and depth >= max_spawn:  # the same limit a spawn from here hits
        return f"Delegation depth limit reached (depth={depth}, max_spawn_depth={max_spawn})."
    return None


def _durable_spec(sid: str, record: dict[str, Any], parent_agent: Any) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """A resume spec from the durable record: its route re-resolved from the task's own routing request."""
    from agent.subagents.routes import resolve_task_routes
    request = record.get("route_request")
    if not isinstance(request, dict) or not record.get("session_id"):
        return None, (f"Subagent '{sid}' ran on a route that cannot be rebuilt after a restart. "
                      "Spawn a new task instead.")
    routes, err = resolve_task_routes([{"goal": record.get("goal"), **request}], delegate_tool_config._load_config(), parent_agent)
    if err or not routes or routes[0].error:
        return None, err or (routes[0].error if routes else "no route")
    return {**record, "route": routes[0], "endpoint": tuple(record.get("endpoint") or ()) or None}, None


def _claim(sid: str, parent_agent: Any, auto: bool = False,
           ) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]], Optional[str]]:
    """``(spec, durable_record, error)``: the in-process record while it is retained, else the durable one. The
    durable claim is the single gate for both: a refusal there refuses the continue even when this caller holds the
    in-process spec (a second continue that fell through to the row, or one from another process, owns it). *auto*:
    the scheduler already claimed the row (``auto_resume._claim``); this takes that claim over."""
    from agent.subagents.resumable import claim as claim_durable
    spec, err = _claim_resume(sid, parent_agent)
    if spec is None and err != _NOT_FOUND.format(sid=sid):
        return None, None, err
    if auto:
        from agent.subagents.auto_resume import CANCELLED, take_claim
        from agent.subagents.resumable import _db_path_for
        record = take_claim(_db_path_for(parent_agent), sid)
        durable_err = None if record is not None else CANCELLED
    else:
        record, durable_err = claim_durable(parent_agent, sid)
    if durable_err:  # the durable row is the one gate: another continue holds it (here or in another process)
        if spec is not None:
            _release_resume(sid, spec)
        return None, None, durable_err
    if spec is None and record is not None:
        spec, err = _durable_spec(sid, record, parent_agent)
        if spec is None:
            if not auto:  # the scheduler settles an automatic refusal against its original claim
                from agent.subagents.resumable import release
                release(parent_agent, sid, record)
            return None, None, err
    return (spec, record, None) if spec else (None, None, err)


def _segment_tip(db: Any, sid: str, session_id: str) -> str:
    """The newest segment of the child's conversation: with ``compression.in_place: false`` a rotation after the
    record was written moved the child on from *session_id* (``get_compression_tip`` skips delegate children)."""
    if db is None:
        return session_id
    from agent.subagents.sessions import stored_child_session
    return stored_child_session(db, sid, [session_id]) or session_id


def _start(
    sid: str, message: str, spec: dict[str, Any], parent_agent: Any, background: bool,
    record: Optional[dict[str, Any]] = None, run_origin: str = "continue",
    built: Optional[list] = None,
) -> tuple[Optional[str], Optional[str]]:
    """Rebuild, hydrate and dispatch the continued child: ``(tool result JSON, None)`` or ``(None, error)`` when
    it was refused before anything ran."""
    from agent.subagents.spawn import (
        _build_children, _oneshot_spawn_budget, _parent_live_home,
    )
    from agent.subagents.batch import _Batch, _capture_origin, _run_batch
    from agent.subagents.live_log import create_live_transcripts

    route = spec["route"]
    if run_origin == "auto":  # the scheduler has no turn to join a result into: it only ever detaches
        from agent.subagents.batch import _resolve_async_wake_sid
        origin = _capture_origin()
        if _resolve_async_wake_sid(origin[0], origin[4]) is None:
            return None, "Not continued: this session cannot receive a detached result."
    with _transcript_store(parent_agent) as db:
        session_id = _segment_tip(db, sid, spec["session_id"])
        history = _conversation(db, session_id) if db is not None else []
        if not history:
            return None, f"Subagent '{sid}' has no saved transcript to continue from. Spawn a new task instead."
        err = _oneshot_spawn_budget(parent_agent, 1)
        if err:
            return None, err
        task_list = [{"goal": message}]  # the run's user turn; the system prompt is rebuilt from the original goal
        live_home = _parent_live_home(parent_agent)
        live_id, writers, paths = create_live_transcripts(
            task_list, None, model=spec.get("model"), provider=route.creds.get("provider"), home=live_home,
        )
        origin = _capture_origin()  # before the build: child construction clobbers the session-id binding
        children, err = _build_children(
            [{"goal": spec["goal"], "context": spec.get("context")}], [None], [route], top_role="leaf",
            max_iterations=delegate_tool_config._get_max_iterations(), parent_agent=parent_agent,
            live_deleg_id=live_id, live_writers=writers,
            rebuild=[{"toolsets": spec.get("toolsets") or None, "model": spec.get("model") or route.creds["model"],
                      "subagent_id": sid, "session_id": session_id, "expect_endpoint": spec.get("endpoint")}],
        )
        if err:
            return None, err
        if built is not None and children:
            built.append(children[0][2])  # the caller's failure path gives it the never-started teardown
        db.sessions.reopen(session_id)  # its close() ended it; the continued child's close() ends it again
        # The row keeps the parent it was delegated from, so its marker keeps naming that parent. The
        # rebuild stamped the delegator's CURRENT segment, a newer id once it rotated by compression;
        # written to the row, that reads as "a continuation of the delegator", not its child (#162922).
        if delegated_from := db.sessions.get(session_id).model_config.get("_delegate_from"):
            children[0][2]._session_init_model_config["_delegate_from"] = delegated_from
        children[0][2]._delegate_continue_history = history
        children[0][2]._delegate_run_origin = run_origin  # a parent's own continue ends automatic resumes of it
        from agent.subagents.resumable import hold_claim, last_workspace
        children[0][2]._delegate_continue_workspace = last_workspace(parent_agent, sid)
        if record is not None:  # a run that fails before it records itself hands the claim back
            hold_claim(children[0][2], parent_agent, sid, record)
        if run_origin == "auto":  # the last word is the parent's: a stop, /stop, /new or replacement since the claim
            from agent.subagents.auto_resume import confirm_start
            from agent.subagents.resumable import _db_path_for
            if cancelled := confirm_start(_db_path_for(parent_agent), sid):
                from agent.subagents.child_run import _close_child, _detach_child
                children[0][2]._delegate_claim = None
                _detach_child(parent_agent, children[0][2])
                _close_child(children[0][2], "Failed to close a cancelled continue's child")
                return None, cancelled
    batch = _Batch(
        task_list, [(0, task_list[0], children[0][2])], parent_agent, route.creds, None, "leaf",
        _get_max_concurrent_children(), live_id, writers, paths, *origin, time.monotonic(), live_home=live_home,
        detached_only=run_origin == "auto",
    )
    return _run_batch(batch, background), None


def _discard_unstarted(parent_agent: Any, built: list[Any]) -> None:
    """A child rebuilt for a continue that then failed before dispatch is attached with its session reopened:
    give it the spawn path's teardown for a child that never started (detach, close — which ends its session
    again). Only reached when nothing was dispatched, so every child in *built* is still this call's."""
    from types import SimpleNamespace
    from agent.subagents.batch import _release_unstarted_child
    for child in built:
        _release_unstarted_child(SimpleNamespace(parent_agent=parent_agent), child)


def _child_profile(spec: dict[str, Any], parent_agent: Any) -> Optional[str]:
    """The child's own profile name: ``delegate_children._profile_for`` over its route's home (the function that
    fills a kept row's ``profile``), so a ``reviewer`` child reads the ``reviewer`` window. None without a store."""
    from tools.delegate_children import _profile_for, parent_db_path
    db_path = parent_db_path(parent_agent)
    if db_path is None:
        return None
    return _profile_for(db_path, getattr(spec.get("route"), "profile_home", None))


def _idle_seconds(spec: dict[str, Any], record: Optional[dict[str, Any]], parent_agent: Any,
                  now: float) -> Optional[float]:
    """How long the child has been idle. ``_finish`` writes ``stopped_at`` at the run's own end, so it is the
    signal; a record without one (boot recovery and the dead-owner reclaim do not stamp it) falls back to the
    ``ended_at`` of the session the spec names. None when neither can be read: the caller fails closed — unless the
    record's outcome says the run was interrupted, in which case the window does not apply at all and this is never
    asked (``_window_exempt``)."""
    stopped = (record or {}).get("stopped_at")
    if isinstance(stopped, (int, float)) and not isinstance(stopped, bool):
        return max(0.0, now - float(stopped))
    session_id = spec.get("session_id")
    if not isinstance(session_id, str) or not session_id:
        return None
    with _transcript_store(parent_agent) as db:
        if db is None:
            return None
        try:
            # A ``Persistence`` handle forwards repositories, not the deprecated shim's verbs:
            # ``sessions.get`` returns the row (``SessionRecord``) that carries ``ended_at``.
            row = db.sessions.get(session_id)
        except Exception:
            logger.debug("resume window: session %s unreadable", session_id, exc_info=True)
            return None
    ended = row.get("ended_at") if isinstance(row, dict) else getattr(row, "ended_at", None)
    return max(0.0, now - float(ended)) if isinstance(ended, (int, float)) and not isinstance(ended, bool) else None


def _resume_cache(spec: dict[str, Any], record: Optional[dict[str, Any]], parent_agent: Any, profile: Optional[str],
                  now: float) -> Any:
    """The child's cache as its saved clock event describes it (``tools.delegate_resume_cache.assess``).

    The event is the child session's own (``sessions.prompt_cache_clock``, F4): no event, or one that reported no
    cache tokens, means nothing is cached to lose and no window applies. The idle age is the event's ``sent_at``
    (the cache's life starts at the request, F8); a hand-written or older event with no usable send time falls back
    to :func:`_idle_seconds`, and a cache nobody can date is refused by the caller rather than called warm.
    """
    from tools.delegate_resume_cache import assess, read_clock
    event = read_clock(parent_agent, spec.get("session_id"))
    return assess(event, profile=profile, now=now,
                  idle_fallback=lambda: _idle_seconds(spec, record, parent_agent, now))


def continue_subagent(subagent_id: Optional[str], message: Optional[str], parent_agent: Any, *, background: bool,
                      auto: bool = False, cold_ok: bool = False) -> str:
    """delegate_task(action='continue'): validate ownership and finished state, then run ``message`` as the
    child's next turn. Returns the usual dispatch handle (new delegation_id, same subagent_id) or, where the
    session joins children inline, the joined result. ``auto``: the ``delegation.auto_resume`` scheduler's
    continue (``auto_resume``), the same claim and dispatch on a stand-in for the parent.
    ``cold_ok``: the parent has seen the cold cost of a resume past the window and takes it anyway."""
    sid, text = (subagent_id or "").strip(), (message or "").strip()
    if not sid or not text:
        return tool_error("action='continue' requires subagent_id (a finished child of yours) and a non-empty "
                          "'message' (its next instruction).")
    refusal = _refusal(parent_agent)
    if refusal:
        return tool_error(refusal)
    spec, record, err = _claim(sid, parent_agent, auto)
    if spec is None:
        return tool_error(err or _NOT_FOUND.format(sid=sid))
    from tools.delegate_resume_cache import COLD, no_age_line, refusal_line
    profile = _child_profile(spec, parent_agent)
    now = time.time()
    # A cold prompt cache is not worth paying for unasked: past the child's window the continue runs nothing, states
    # what the resume would cost, and a second call with cold_ok=true proceeds. The window prices a run that ENDED
    # and then sat idle only: an interrupted one (its record's outcome ``interrupted`` or ``unknown``: a gateway
    # restart, a crash, a stop mid-run) is resumed whatever its age, as a warm child is. The child's own clock event
    # decides — its tier the window, its tokens the cost — and a child with no event (nothing cached to lose) has
    # no window at all.
    stale: Optional[str] = None
    if _window_exempt(record):
        logger.info("resume window: %s exempt (outcome %s)", sid, (record or {}).get("outcome"))
    else:
        cache = _resume_cache(spec, record, parent_agent, profile, now)
        if cache.no_window:
            logger.info("resume window: %s has no clock event (nothing cached to lose); continuing", sid)
        elif cache.undated:  # a window is set but no age can be read: fail closed
            stale = no_age_line(sid, profile, cache.window_seconds or 0)
        elif cache.state == COLD:
            if cold_ok:
                logger.info("resume window: %s is cold (%s tokens, %s); cold_ok=true takes it", sid, cache.tokens,
                            cache.cost_usd if cache.cost_usd is not None else "unpriced")
            else:
                stale = refusal_line(sid, profile, cache)
    if stale:
        _release_resume(sid, spec)
        if record is not None:
            from agent.subagents.resumable import release
            release(parent_agent, sid, record)
        return tool_error(stale)
    built: list[Any] = []
    try:
        result, err = _start(sid, text, spec, parent_agent, background, record,
                             "auto" if auto else "continue", built=built)
    except Exception as exc:
        logger.warning("delegate_task continue of %s failed before dispatch", sid, exc_info=True)
        result, err = None, f"Could not continue subagent '{sid}': {exc}"
    if result is None:
        _discard_unstarted(parent_agent, built)
        _release_resume(sid, spec)
        if record is not None and not auto:
            from agent.subagents.resumable import release
            release(parent_agent, sid, record)
        return tool_error(err)
    return result

