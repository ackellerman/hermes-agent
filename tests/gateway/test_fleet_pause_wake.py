"""Red tests for the ``fleet-pause`` control verb and the registered-session wake.

Plan ``fleet-pause-wake`` step 1. Every test imports ``gateway.fleet_pause`` inside
its own body (never at module level) so each one reports its own failure, and every
store call it makes by hand runs in a worker thread joined with a 10 s timeout: a
re-entered ``SessionStore._lock`` hangs, it never raises.
"""

import asyncio
import threading
import time
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.run_shutdown import GatewayShutdownMixin
from gateway.session import SessionEntry, SessionSource, SessionStore
from gateway.session_lifecycle import _now
from gateway.turn_context import TurnContext
from tests.gateway.restart_test_helpers import (
    RestartTestAdapter,
    make_restart_runner,
    make_restart_source,
)
from tests.gateway.test_restart_resume_pending import _make_source, _make_store

T = "held: x"
B1 = "B1"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _restart_store(tmp_path):
    """A "restart": a NEW SessionStore loaded from the same ``sessions_dir``."""
    store = SessionStore(sessions_dir=tmp_path, config=GatewayConfig())
    with store._lock:
        store._ensure_loaded_locked()
    return store


def _threaded(fn, *args, **kwargs):
    """Run a store call in a worker thread; fail loudly when it has not finished."""
    box = {}

    def _run():
        try:
            box["value"] = fn(*args, **kwargs)
        except Exception as exc:
            box["error"] = exc

    worker = threading.Thread(target=_run, daemon=True)
    worker.start()
    worker.join(10)
    assert not worker.is_alive(), f"{getattr(fn, '__name__', fn)} did not finish in 10 s"
    if "error" in box:
        raise box["error"]
    return box["value"]


def _mutate(store, session_key, **fields):
    """Set fields on the store's OWN entry (re-read, never a stale copy) and persist."""
    entry = store._entries[session_key]
    for name, value in fields.items():
        setattr(entry, name, value)
    _threaded(store._save)


def _verb(runner):
    from gateway.fleet_pause import fleet_pause_verb

    return fleet_pause_verb(runner)


def _mark(runner, session_key, note=T, batch=B1):
    return _threaded(
        _verb(runner),
        {"op": "mark", "session_key": session_key, "note": note, "batch": batch},
    )


def _prepare_message(runner, entry, message, *, fleet_pause_resume):
    """Through the production ``TurnRunner._prepare_turn_message``."""
    from gateway.run_turn_runner import TurnRunner

    ctx = TurnContext(
        session_key=entry.session_key,
        message=message,
        history=[],
        source=entry.origin,
        fleet_pause_resume=fleet_pause_resume,
    )
    persisted, _timestamp = TurnRunner(runner, ctx)._prepare_turn_message([])
    return ctx.message, persisted


def _quiet_shape_runner(runner):
    """The runner-side stubs ``_hmwa_shape_agent_response`` needs, nothing else."""
    runner._is_intentional_silence = lambda *_args, **_kwargs: False
    runner._clear_restart_failure_count = AsyncMock()
    return runner


async def _shape(runner, entry, agent_result, *, fleet_pause_resume=None, started_at=None):
    from gateway.run_turn_persistence import GatewayTurnPersistenceMixin

    kwargs = {}
    if fleet_pause_resume is not None:
        kwargs["fleet_pause_resume"] = fleet_pause_resume
    return await asyncio.wait_for(
        GatewayTurnPersistenceMixin._hmwa_shape_agent_response(
            runner,
            agent_result,
            entry.origin,
            [],
            entry,
            entry.session_key,
            entry.session_key,
            1,
            entry.session_id,
            "telegram",
            time.time() if started_at is None else started_at,
            **kwargs,
        ),
        30,
    )


async def _drive_drain(monkeypatch, runner, *, graceful=True, keys=()):
    """``_stop_drain_active_work`` with the drain stubbed (bounded by 30 s)."""

    async def _drain(_timeout, _cron_timeout):
        if graceful:
            for key in keys:
                runner._running_agents.pop(key, None)
            return {}, False
        return {key: runner._running_agents.get(key) for key in keys}, True

    monkeypatch.setattr(runner, "_drain_active_agents", _drain)
    ctx = GatewayShutdownMixin._StopContext(deferred_count=lambda: 0)
    ctx.started_at = time.monotonic()
    return await asyncio.wait_for(runner._stop_drain_active_work(5.0, ctx), 30)


# ---------------------------------------------------------------------------
# The verb
# ---------------------------------------------------------------------------


def test_ping_answers_with_verb_and_version(tmp_path):
    from gateway.fleet_pause import fleet_pause_verb

    runner, _adapter = make_restart_runner()
    runner.session_store = _make_store(tmp_path)
    handler = fleet_pause_verb(runner)

    assert handler({"op": "ping"}) == {"ok": True, "verb": "fleet-pause", "version": 1}
    assert handler({"op": "nope"})["ok"] is False
    assert handler({})["ok"] is False
    assert isinstance(handler({"op": "nope"}).get("error"), str)


def test_mark_sets_the_fleet_pause_fields_and_starts_no_turn(tmp_path):
    from gateway.fleet_pause import fleet_pause_verb

    store = _make_store(tmp_path)
    source = _make_source(chat_id="mark-one")
    entry = store.get_or_create_session(source)
    key = entry.session_key
    runner, adapter = make_restart_runner()
    runner.session_store = store
    adapter.handle_message = AsyncMock()
    running_before = dict(runner._running_agents)
    running_ts_before = dict(runner._running_agents_ts)

    answer = _threaded(
        fleet_pause_verb(runner),
        {"op": "mark", "session_key": key, "note": T, "batch": B1},
    )
    assert answer["ok"] is True

    def _check(candidate):
        assert candidate.resume_pending is True
        assert candidate.resume_reason == "fleet_pause"
        assert candidate.resume_note == T
        assert candidate.fleet_pause_batch == B1
        assert candidate.last_resume_marked_at is not None
        assert candidate.fleet_pause_marked_at is not None
        assert candidate.fleet_pause_interrupted is False
        assert candidate.fleet_pause_resumed_at is None

    _check(store._entries[key])
    # A restart reads every one of those fields back from disk.
    _check(_restart_store(tmp_path)._entries[key])

    # A re-mark starts the mark over: the interrupted flag that a mid-turn re-mark
    # set is reset by the verb's own mark.
    assert _threaded(store.mark_resume_pending, key, "restart_timeout") is True
    interrupted = store._entries[key]
    assert interrupted.resume_reason == "fleet_pause"
    assert interrupted.resume_note == T
    assert interrupted.fleet_pause_interrupted is True
    assert _threaded(
        fleet_pause_verb(runner),
        {"op": "mark", "session_key": key, "note": T, "batch": B1},
    )["ok"] is True
    assert store._entries[key].fleet_pause_interrupted is False

    adapter.handle_message.assert_not_called()
    assert dict(runner._running_agents) == running_before
    assert dict(runner._running_agents_ts) == running_ts_before

    # Second leg: a store that was never read before (lazy load) still marks, and a
    # third, fresh store over the same dir lists the entry.
    other = store.get_or_create_session(_make_source(chat_id="mark-two"))
    lazy = SessionStore(sessions_dir=tmp_path, config=GatewayConfig())
    assert lazy._loaded is False
    runner.session_store = lazy
    assert _threaded(
        fleet_pause_verb(runner),
        {"op": "mark", "session_key": other.session_key, "note": T, "batch": B1},
    )["ok"] is True

    reader, _reader_adapter = make_restart_runner()
    reader.session_store = SessionStore(sessions_dir=tmp_path, config=GatewayConfig())
    listing = _threaded(fleet_pause_verb(reader), {"op": "list"})
    assert listing["ok"] is True
    keys = [row["session_key"] for row in listing["entries"]]
    assert key in keys
    assert other.session_key in keys


def test_mark_refuses_unknown_key_and_suspended_entry(tmp_path):
    from gateway.fleet_pause import fleet_pause_verb

    store = _make_store(tmp_path)
    known = store.get_or_create_session(_make_source(chat_id="refuse-known"))
    stopped = store.get_or_create_session(_make_source(chat_id="refuse-stopped"))
    assert store.suspend_session(stopped.session_key) is True
    runner, _adapter = make_restart_runner()
    runner.session_store = store
    handler = fleet_pause_verb(runner)
    before = {key: item.to_dict() for key, item in store._entries.items()}

    unknown = _threaded(
        handler, {"op": "mark", "session_key": "agent:main:telegram:dm:absent", "note": T}
    )
    assert unknown["ok"] is False
    assert isinstance(unknown.get("error"), str)

    suspended = _threaded(
        handler, {"op": "mark", "session_key": stopped.session_key, "note": T}
    )
    assert suspended["ok"] is False
    assert isinstance(suspended.get("error"), str)

    after = {key: item.to_dict() for key, item in store._entries.items()}
    assert after == before
    assert store._entries[known.session_key].resume_pending is False


def test_mark_caps_note_and_batch_and_refuses_non_text_note(tmp_path):
    from gateway.fleet_pause import fleet_pause_verb

    store = _make_store(tmp_path)
    long_note = store.get_or_create_session(_make_source(chat_id="cap-note"))
    long_batch = store.get_or_create_session(_make_source(chat_id="cap-batch"))
    refused = store.get_or_create_session(_make_source(chat_id="cap-refused"))
    runner, _adapter = make_restart_runner()
    runner.session_store = store
    handler = fleet_pause_verb(runner)

    note = "a" * 1499 + "b" + "c" * 500
    answer = _threaded(
        handler, {"op": "mark", "session_key": long_note.session_key, "note": note}
    )
    assert answer["ok"] is True
    assert answer["truncated"] is True
    assert store._entries[long_note.session_key].resume_note == note[:1500]
    assert store._entries[long_note.session_key].resume_note.endswith("b")

    batch = "x" * 119 + "y" + "z" * 180
    answer = _threaded(
        handler,
        {
            "op": "mark",
            "session_key": long_batch.session_key,
            "note": T,
            "batch": batch,
        },
    )
    assert answer["ok"] is True
    assert answer["truncated"] is False
    assert store._entries[long_batch.session_key].fleet_pause_batch == batch[:120]

    non_text = _threaded(
        handler, {"op": "mark", "session_key": refused.session_key, "note": 5}
    )
    assert non_text["ok"] is False
    missing = _threaded(handler, {"op": "mark", "note": T})
    assert missing["ok"] is False
    assert store._entries[refused.session_key].resume_pending is False
    assert store._entries[refused.session_key].resume_note is None


# ---------------------------------------------------------------------------
# The wake
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_restart_wakes_exactly_the_marked_sessions_with_their_note(tmp_path):
    from gateway.fleet_pause import build_fleet_pause_note, fleet_pause_verb

    store = _make_store(tmp_path)
    telegram = store.get_or_create_session(_make_source(chat_id="wake-tg"))
    discord = store.get_or_create_session(
        _make_source(platform=Platform.DISCORD, chat_id="wake-dc")
    )
    idle = store.get_or_create_session(_make_source(chat_id="wake-idle"))
    runner, _adapter = make_restart_runner()
    runner.session_store = store
    for entry in (telegram, discord):
        assert _threaded(
            fleet_pause_verb(runner),
            {
                "op": "mark",
                "session_key": entry.session_key,
                "note": T,
                "batch": B1,
            },
        )["ok"] is True

    after, telegram_adapter = make_restart_runner()
    after.session_store = _restart_store(tmp_path)
    telegram_adapter.handle_message = AsyncMock()

    assert after._schedule_resume_pending_sessions() == 1
    for _ in range(20):
        await asyncio.sleep(0)
    telegram_adapter.handle_message.assert_awaited_once()
    event = telegram_adapter.handle_message.await_args.args[0]
    assert event.internal is True
    assert event.text == ""
    assert event.metadata["fleet_pause_resume"] is True
    assert event.source.chat_id == "wake-tg"

    # The marked session whose adapter was down at boot wakes on its own reconnect.
    discord_adapter = RestartTestAdapter()
    discord_adapter.handle_message = AsyncMock()
    after.adapters[Platform.DISCORD] = discord_adapter
    assert after._schedule_resume_pending_sessions(platform=Platform.DISCORD) == 1
    for _ in range(20):
        await asyncio.sleep(0)
    discord_adapter.handle_message.assert_awaited_once()
    second = discord_adapter.handle_message.await_args.args[0]
    assert second.internal is True
    assert second.text == ""
    assert second.metadata["fleet_pause_resume"] is True
    assert second.source.chat_id == "wake-dc"

    expected = build_fleet_pause_note(B1, T, interrupted=False)
    for entry in (telegram, discord):
        message, _persisted = _prepare_message(
            after,
            after.session_store._entries[entry.session_key],
            "",
            fleet_pause_resume=True,
        )
        assert message == expected
        assert "ask what they would like to do next" not in message
        assert "ask the user" not in message
    assert after.session_store._entries[idle.session_key].resume_pending is False


@pytest.mark.asyncio
async def test_unmarked_dormant_session_is_never_woken(tmp_path, monkeypatch):
    from gateway.fleet_pause import fleet_pause_verb

    store = _make_store(tmp_path)
    marked = store.get_or_create_session(_make_source(chat_id="dormant-marked"))
    dormant = [
        store.get_or_create_session(_make_source(chat_id=f"dormant-{index}"))
        for index in range(5)
    ]
    _mutate(store, dormant[0].session_key, updated_at=_now() - timedelta(days=3))
    store.append_to_transcript(
        dormant[1].session_id,
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "function": {"name": "x", "arguments": "{}"}}],
        },
    )
    store.append_to_transcript(
        dormant[1].session_id,
        {"role": "tool", "tool_call_id": "c1", "content": "result"},
    )

    runner, _adapter = make_restart_runner()
    runner.session_store = store
    assert _threaded(
        fleet_pause_verb(runner),
        {"op": "mark", "session_key": marked.session_key, "note": T, "batch": B1},
    )["ok"] is True
    await _drive_drain(monkeypatch, runner, graceful=True)

    after, after_adapter = make_restart_runner()
    after.session_store = _restart_store(tmp_path)
    after_adapter.handle_message = AsyncMock()
    assert after._schedule_resume_pending_sessions() == 1
    for _ in range(20):
        await asyncio.sleep(0)

    after_adapter.handle_message.assert_awaited_once()
    event = after_adapter.handle_message.await_args.args[0]
    assert event.source.chat_id == "dormant-marked"
    for entry in after.session_store._entries.values():
        if entry.session_key != marked.session_key:
            assert entry.resume_pending is False


@pytest.mark.asyncio
async def test_mark_one_hour_before_shutdown_wakes_and_nine_hours_is_cleared(
    tmp_path, monkeypatch
):
    from gateway.fleet_pause import fleet_pause_verb

    store = _make_store(tmp_path)
    recent = store.get_or_create_session(_make_source(chat_id="age-1h"))
    stale = store.get_or_create_session(_make_source(chat_id="age-9h"))
    skew = store.get_or_create_session(_make_source(chat_id="age-skew"))
    runner, _adapter = make_restart_runner()
    runner.session_store = store
    for entry in (recent, stale, skew):
        assert _threaded(
            fleet_pause_verb(runner),
            {
                "op": "mark",
                "session_key": entry.session_key,
                "note": T,
                "batch": B1,
            },
        )["ok"] is True
    hour_ago = _now() - timedelta(hours=1)
    nine_hours_ago = _now() - timedelta(hours=9)
    _mutate(
        store,
        recent.session_key,
        fleet_pause_marked_at=hour_ago,
        last_resume_marked_at=hour_ago,
    )
    _mutate(
        store,
        stale.session_key,
        fleet_pause_marked_at=nine_hours_ago,
        last_resume_marked_at=nine_hours_ago,
    )
    # The 8 h cap counts from fleet_pause_marked_at, never from the shutdown's own
    # re-stamp: this mark is 9 h old although last_resume_marked_at is 10 min old.
    _mutate(
        store,
        skew.session_key,
        fleet_pause_marked_at=nine_hours_ago,
        last_resume_marked_at=_now() - timedelta(minutes=10),
    )

    await _drive_drain(monkeypatch, runner, graceful=True)

    kept = store._entries[recent.session_key]
    assert kept.resume_pending is True
    assert kept.resume_reason == "fleet_pause"
    assert kept.resume_note == T
    assert abs((kept.last_resume_marked_at - _now()).total_seconds()) <= 60
    # The pass re-stamps last_resume_marked_at only: the mark's own stamp still dates
    # the seat's registration (3600 +/- 120 s), so the cap is not extended each boot.
    assert abs((kept.fleet_pause_marked_at - _now()).total_seconds() + 3600) <= 120
    expired = store._entries[stale.session_key]
    assert expired.resume_pending is False
    assert expired.resume_reason is None
    assert expired.resume_note is None
    by_age = store._entries[skew.session_key]
    assert by_age.resume_pending is False
    assert by_age.resume_reason is None
    assert by_age.resume_note is None

    after, after_adapter = make_restart_runner()
    after.session_store = _restart_store(tmp_path)
    after_adapter.handle_message = AsyncMock()
    # Control: marked AFTER the pass, stamps then moved 61 minutes back by hand. Only
    # the pass re-stamps, so boot freshness (3600 s from last_resume_marked_at) skips it.
    control = after.session_store.get_or_create_session(
        _make_source(chat_id="age-control")
    )
    assert _threaded(
        fleet_pause_verb(after),
        {"op": "mark", "session_key": control.session_key, "note": T, "batch": B1},
    )["ok"] is True
    _mutate(
        after.session_store,
        control.session_key,
        fleet_pause_marked_at=_now() - timedelta(minutes=61),
        last_resume_marked_at=_now() - timedelta(minutes=61),
    )

    assert after._schedule_resume_pending_sessions() == 1
    for _ in range(20):
        await asyncio.sleep(0)
    after_adapter.handle_message.assert_awaited_once()
    event = after_adapter.handle_message.await_args.args[0]
    assert event.source.chat_id == "age-1h"


@pytest.mark.asyncio
async def test_mid_turn_session_at_the_drain_keeps_fleet_pause_and_note(
    tmp_path, monkeypatch
):
    from gateway.fleet_pause import build_fleet_pause_note, fleet_pause_verb

    store = _make_store(tmp_path)
    entry = store.get_or_create_session(_make_source(chat_id="mid-turn"))
    direct = store.get_or_create_session(_make_source(chat_id="mid-turn-direct"))
    runner, _adapter = make_restart_runner()
    runner.session_store = store
    for candidate in (entry, direct):
        assert _threaded(
            fleet_pause_verb(runner),
            {
                "op": "mark",
                "session_key": candidate.session_key,
                "note": T,
                "batch": B1,
            },
        )["ok"] is True

    runner._running_agents[entry.session_key] = MagicMock()
    await _drive_drain(
        monkeypatch, runner, graceful=False, keys=(entry.session_key,)
    )

    kept = store._entries[entry.session_key]
    assert kept.resume_pending is True
    assert kept.resume_reason == "fleet_pause"
    assert kept.resume_note == T
    assert kept.fleet_pause_interrupted is True

    # A mid-turn re-mark for another reason keeps the same fields.
    assert (
        _threaded(store.mark_resume_pending, direct.session_key, "restart_timeout")
        is True
    )
    refreshed = store._entries[direct.session_key]
    assert refreshed.resume_pending is True
    assert refreshed.resume_reason == "fleet_pause"
    assert refreshed.resume_note == T
    assert refreshed.fleet_pause_interrupted is True

    message, _persisted = _prepare_message(
        runner, kept, "", fleet_pause_resume=True
    )
    assert message == build_fleet_pause_note(B1, T, interrupted=True)


@pytest.mark.asyncio
async def test_completion_turn_during_the_drain_keeps_the_mark_and_still_wakes(
    tmp_path, monkeypatch
):
    from gateway.fleet_pause import build_fleet_pause_note, fleet_pause_verb

    store = _make_store(tmp_path)
    entry = store.get_or_create_session(_make_source(chat_id="drain-done"))
    runner, _adapter = make_restart_runner()
    runner.session_store = store
    _quiet_shape_runner(runner)
    assert _threaded(
        fleet_pause_verb(runner),
        {"op": "mark", "session_key": entry.session_key, "note": T, "batch": B1},
    )["ok"] is True

    runner._running_agents[entry.session_key] = MagicMock()
    response, _intentional, _messages = await _shape(
        runner, entry, {"final_response": "done", "completed": True, "messages": []}
    )
    assert response == "done"
    assert store._entries[entry.session_key].resume_pending is True

    await _drive_drain(monkeypatch, runner, graceful=True, keys=(entry.session_key,))
    kept = store._entries[entry.session_key]
    assert kept.resume_reason == "fleet_pause"
    assert kept.resume_note == T
    assert kept.fleet_pause_interrupted is False

    after, after_adapter = make_restart_runner()
    after.session_store = _restart_store(tmp_path)
    after_adapter.handle_message = AsyncMock()
    assert after._schedule_resume_pending_sessions() == 1
    for _ in range(20):
        await asyncio.sleep(0)
    after_adapter.handle_message.assert_awaited_once()
    message, _persisted = _prepare_message(
        after,
        after.session_store._entries[entry.session_key],
        "",
        fleet_pause_resume=True,
    )
    assert message == build_fleet_pause_note(B1, T, interrupted=False)


@pytest.mark.asyncio
async def test_unflagged_turn_neither_clears_nor_gets_the_note_and_the_flagged_turn_does(
    tmp_path,
):
    from gateway.fleet_pause import build_fleet_pause_note, fleet_pause_verb

    store = _make_store(tmp_path)
    entry = store.get_or_create_session(_make_source(chat_id="flag-leg"))
    runner, _adapter = make_restart_runner()
    runner.session_store = store
    _quiet_shape_runner(runner)
    assert _threaded(
        fleet_pause_verb(runner),
        {"op": "mark", "session_key": entry.session_key, "note": T, "batch": B1},
    )["ok"] is True

    plain, _persisted = _prepare_message(
        runner, entry, "hello", fleet_pause_resume=False
    )
    assert plain == "hello"
    assert "fleet restart" not in plain
    assert "back online" not in plain

    completed = {"final_response": "done", "completed": True, "messages": []}
    await _shape(runner, entry, completed)
    kept = store._entries[entry.session_key]
    assert kept.resume_pending is True
    assert kept.resume_reason == "fleet_pause"
    assert kept.resume_note == T
    assert kept.fleet_pause_resumed_at is None

    flagged, _persisted = _prepare_message(
        runner, entry, "", fleet_pause_resume=True
    )
    assert flagged == build_fleet_pause_note(B1, T, interrupted=False)

    await _shape(runner, entry, completed, fleet_pause_resume=True)
    done = store._entries[entry.session_key]
    assert done.resume_pending is False
    assert done.resume_reason is None
    assert done.resume_note is None
    assert done.fleet_pause_batch is None
    assert done.fleet_pause_interrupted is False
    assert done.fleet_pause_resumed_at is not None

    # A turn that started before the seat re-registered (the seat re-marked itself
    # while its own resume turn was running) must not clear the newer mark.
    assert _threaded(
        fleet_pause_verb(runner),
        {"op": "mark", "session_key": entry.session_key, "note": T, "batch": B1},
    )["ok"] is True
    re_marked = store._entries[entry.session_key]
    started_before = re_marked.fleet_pause_marked_at.timestamp() - 60
    assert (
        _threaded(store.complete_fleet_pause_resume, entry.session_key, started_before)
        is False
    )
    survivor = store._entries[entry.session_key]
    assert survivor.resume_pending is True
    assert survivor.resume_note == T
    assert survivor.fleet_pause_resumed_at is None


@pytest.mark.asyncio
async def test_claimed_obligation_clear_keeps_the_fleet_pause_mark(tmp_path):
    from gateway.fleet_pause import fleet_pause_verb

    store = _make_store(tmp_path)
    paused = store.get_or_create_session(_make_source(chat_id="claim-paused"))
    timed = store.get_or_create_session(_make_source(chat_id="claim-timeout"))
    runner, _adapter = make_restart_runner()
    runner.session_store = store
    assert _threaded(
        fleet_pause_verb(runner),
        {"op": "mark", "session_key": paused.session_key, "note": T, "batch": B1},
    )["ok"] is True
    assert (
        _threaded(store.mark_resume_pending, timed.session_key, "restart_timeout")
        is True
    )

    rows = [{"session_key": paused.session_key}, {"session_key": timed.session_key}]
    sendable = await asyncio.wait_for(
        runner._clear_resume_pending_for_claimed_obligations(rows), 30
    )

    assert [row["session_key"] for row in sendable] == [
        paused.session_key,
        timed.session_key,
    ]
    kept = store._entries[paused.session_key]
    assert kept.resume_pending is True
    assert kept.resume_reason == "fleet_pause"
    assert kept.resume_note == T
    cleared = store._entries[timed.session_key]
    assert cleared.resume_pending is False
    assert cleared.resume_reason is None


@pytest.mark.asyncio
async def test_list_reports_pending_then_resumed_and_failed_resume_stays_marked(
    tmp_path,
):
    from gateway.fleet_pause import fleet_pause_verb

    store = _make_store(tmp_path)
    first = store.get_or_create_session(_make_source(chat_id="aaa"))
    second = store.get_or_create_session(_make_source(chat_id="bbb"))
    old = store.get_or_create_session(_make_source(chat_id="ccc"))
    never = store.get_or_create_session(_make_source(chat_id="ddd"))
    runner, _adapter = make_restart_runner()
    runner.session_store = store
    _quiet_shape_runner(runner)
    for entry in (first, second):
        assert _threaded(
            fleet_pause_verb(runner),
            {
                "op": "mark",
                "session_key": entry.session_key,
                "note": T,
                "batch": B1,
            },
        )["ok"] is True

    listing = _threaded(fleet_pause_verb(runner), {"op": "list"})
    assert listing["ok"] is True
    assert listing["entries"] == [
        {"session_key": first.session_key, "marked": True, "resumed_at": None},
        {"session_key": second.session_key, "marked": True, "resumed_at": None},
    ]

    completed = {"final_response": "done", "completed": True, "messages": []}
    await _shape(runner, first, completed, fleet_pause_resume=True)
    await _shape(
        runner,
        second,
        {"final_response": "", "failed": True, "messages": []},
        fleet_pause_resume=True,
    )

    _mutate(
        store, old.session_key, fleet_pause_resumed_at=_now() - timedelta(hours=25)
    )

    listing = _threaded(fleet_pause_verb(runner), {"op": "list"})
    assert listing["ok"] is True
    entries = listing["entries"]
    assert [row["session_key"] for row in entries] == [
        first.session_key,
        second.session_key,
    ]
    assert entries[0] == {
        "session_key": first.session_key,
        "marked": False,
        "resumed_at": entries[0]["resumed_at"],
    }
    assert isinstance(entries[0]["resumed_at"], float)
    assert abs(entries[0]["resumed_at"] - time.time()) <= 60
    assert entries[1] == {
        "session_key": second.session_key,
        "marked": True,
        "resumed_at": None,
    }
    listed = {row["session_key"] for row in entries}
    assert old.session_key not in listed
    assert never.session_key not in listed

    # ``fleet_pause_resumed_at`` survives a reload: a FRESH store over the same dir
    # (a restart) still reports the resumed key, marked False with an epoch float.
    reloaded_runner, _reloaded_adapter = make_restart_runner()
    reloaded_runner.session_store = _restart_store(tmp_path)
    reloaded = _threaded(fleet_pause_verb(reloaded_runner), {"op": "list"})
    assert reloaded["ok"] is True
    rows = {row["session_key"]: row for row in reloaded["entries"]}
    assert rows[first.session_key]["marked"] is False
    assert isinstance(rows[first.session_key]["resumed_at"], float)
    assert abs(rows[first.session_key]["resumed_at"] - time.time()) <= 60
    assert rows[second.session_key]["marked"] is True
    assert rows[second.session_key]["resumed_at"] is None


@pytest.mark.asyncio
async def test_clear_removes_the_mark_and_the_next_restart_wakes_nothing(tmp_path):
    from gateway.fleet_pause import fleet_pause_verb

    store = _make_store(tmp_path)
    entry = store.get_or_create_session(_make_source(chat_id="clear-me"))
    runner, _adapter = make_restart_runner()
    runner.session_store = store
    assert _threaded(
        fleet_pause_verb(runner),
        {"op": "mark", "session_key": entry.session_key, "note": T, "batch": B1},
    )["ok"] is True

    # A clear that names no session is refused, and leaves the mark alone.
    assert _threaded(fleet_pause_verb(runner), {"op": "clear"})["ok"] is False
    assert (
        _threaded(fleet_pause_verb(runner), {"op": "clear", "session_key": ""})["ok"]
        is False
    )
    assert store._entries[entry.session_key].resume_pending is True

    cleared = _threaded(
        fleet_pause_verb(runner), {"op": "clear", "session_key": entry.session_key}
    )
    assert cleared == {
        "ok": True,
        "session_key": entry.session_key,
        "cleared": True,
    }
    unmarked = store._entries[entry.session_key]
    assert unmarked.resume_pending is False
    assert unmarked.resume_reason is None
    assert unmarked.resume_note is None
    assert unmarked.fleet_pause_batch is None

    again = _threaded(
        fleet_pause_verb(runner), {"op": "clear", "session_key": entry.session_key}
    )
    assert again["cleared"] is False

    after, after_adapter = make_restart_runner()
    after.session_store = _restart_store(tmp_path)
    after_adapter.handle_message = AsyncMock()
    assert after._schedule_resume_pending_sessions() == 0
    for _ in range(10):
        await asyncio.sleep(0)
    after_adapter.handle_message.assert_not_called()

    # A plain restart_timeout mark is not ours to clear.
    other = after.session_store.get_or_create_session(
        _make_source(chat_id="clear-other")
    )
    assert (
        _threaded(after.session_store.mark_resume_pending, other.session_key, "restart_timeout")
        is True
    )
    not_ours = _threaded(
        fleet_pause_verb(after), {"op": "clear", "session_key": other.session_key}
    )
    assert not_ours["cleared"] is False
    still = after.session_store._entries[other.session_key]
    assert still.resume_pending is True
    assert still.resume_reason == "restart_timeout"

    # A flagged turn whose mark was cleared between scheduling and the turn still
    # gets a non-blank recovery note.
    message, _persisted = _prepare_message(
        after,
        after.session_store._entries[entry.session_key],
        "",
        fleet_pause_resume=True,
    )
    assert message
    assert "back online" in message


@pytest.mark.asyncio
async def test_verb_answers_over_the_control_socket(tmp_path):
    from gateway.control_socket import GatewayControlServer, query_gateway_control
    from gateway.fleet_pause import fleet_pause_verb

    store = _make_store(tmp_path)
    entry = store.get_or_create_session(_make_source(chat_id="socket"))
    runner, _adapter = make_restart_runner()
    runner.session_store = store
    home = tmp_path / "home"
    home.mkdir()
    server = GatewayControlServer(
        home, verb_handlers={"fleet-pause": fleet_pause_verb(runner)}
    )
    assert await server.start()
    try:
        loop = asyncio.get_running_loop()
        ping = await loop.run_in_executor(
            None,
            lambda: query_gateway_control(home, "fleet-pause", params={"op": "ping"}),
        )
        assert ping == {"ok": True, "verb": "fleet-pause", "version": 1}
        marked = await loop.run_in_executor(
            None,
            lambda: query_gateway_control(
                home,
                "fleet-pause",
                params={
                    "op": "mark",
                    "session_key": entry.session_key,
                    "note": T,
                    "batch": B1,
                },
            ),
        )
        assert marked["ok"] is True
        assert marked["marked"] is True
        listing = await loop.run_in_executor(
            None,
            lambda: query_gateway_control(home, "fleet-pause", params={"op": "list"}),
        )
        assert listing["ok"] is True
        assert {
            "session_key": entry.session_key,
            "marked": True,
            "resumed_at": None,
        } in listing["entries"]
    finally:
        await server.stop()


def test_fleet_pause_note_text():
    from gateway.fleet_pause import build_fleet_pause_note
    from gateway.run import build_resume_recovery_note

    assert build_fleet_pause_note("B1", "held: x", interrupted=False) == (
        "[System note: You paused new delegations for a fleet restart "
        "(registry batch B1); the gateway is now back online. "
        "Resume what you held. Your reply at the pause: held: x]"
    )
    assert build_fleet_pause_note(None, "held: x", interrupted=False) == (
        "[System note: You paused new delegations for a fleet restart; "
        "the gateway is now back online. Resume what you held. "
        "Your reply at the pause: held: x]"
    )
    cut = (
        "A turn of yours was also cut off by the restart: do NOT re-run tool calls "
        "whose results already appear in the history."
    )
    assert build_fleet_pause_note("B1", "held: x", interrupted=True) == (
        "[System note: You paused new delegations for a fleet restart "
        "(registry batch B1); the gateway is now back online. "
        "Resume what you held. " + cut + " Your reply at the pause: held: x]"
    )
    assert "ask what they would like to do next" in build_resume_recovery_note(
        "restart_timeout", ""
    )


# ---------------------------------------------------------------------------
# The flag's hops
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_resume_event_keeps_its_flag_through_handle_message(tmp_path):
    from gateway.fleet_pause import fleet_pause_verb

    store = _make_store(tmp_path)
    source = make_restart_source(chat_id="flag-path-chat")
    runner, _adapter = make_restart_runner()
    runner.session_store = store
    session_key = runner._session_key_for_source(source)
    entry = store.get_or_create_session(source)
    assert entry.session_key == session_key
    assert _threaded(
        fleet_pause_verb(runner),
        {"op": "mark", "session_key": session_key, "note": T, "batch": B1},
    )["ok"] is True

    replayed = _restart_store(tmp_path)
    after, adapter = make_restart_runner()
    after.session_store = MagicMock()
    after.session_store._entries = dict(replayed._entries)
    after.session_store.get_or_create_session.return_value = None

    after._handle_message = GatewayRunner._handle_message.__get__(after, GatewayRunner)
    after._release_running_agent_state = GatewayRunner._release_running_agent_state.__get__(
        after, GatewayRunner
    )
    after._check_slash_access = lambda *_args, **_kwargs: None
    after._begin_session_run_generation = lambda session_key: 1
    after._is_session_run_current = lambda session_key, generation: True
    after._invalidate_session_run_generation = lambda *_args, **_kwargs: 0
    after._claim_active_session_slot = lambda session_key, source: (object(), None)
    after._busy_ack_ts = {}
    after._post_turn_goal_continuation = AsyncMock()

    seen = []

    async def _fake_run(event, source, _quick_key, run_generation):
        seen.append(event)
        return "RESUMED OK"

    after._handle_message_with_agent = _fake_run
    adapter.set_message_handler(after._handle_message)
    adapter.send = AsyncMock()
    adapter._keep_typing = AsyncMock()
    adapter._stop_typing_refresh = AsyncMock()
    adapter._send_with_retry = AsyncMock(return_value=MagicMock(success=True))
    adapter._run_processing_hook = AsyncMock()

    assert after._schedule_resume_pending_sessions() == 1
    # Bounded wait on the condition (the drain dispatches on the loop), not a fixed sleep.
    deadline = time.monotonic() + 10
    while len(seen) < 1 and time.monotonic() < deadline:
        await asyncio.sleep(0.01)
    assert len(seen) == 1
    # The self-bounce would be re-dispatched in the same drain: give a second one a
    # bounded window to land, then pin that it did not.
    settle = time.monotonic() + 0.5
    while len(seen) == 1 and time.monotonic() < settle:
        await asyncio.sleep(0.01)

    assert len(seen) == 1
    event = seen[0]
    assert event.internal is True
    assert event.metadata["fleet_pause_resume"] is True


class _HopSeen(BaseException):
    """Stop a driven turn at the hop under test."""


async def _hop_runner(tmp_path, monkeypatch, history, session_key):
    """The ``_handle_message_with_agent`` stub block of the stale-skill-notice test."""
    monkeypatch.setattr("gateway.run._load_gateway_config", dict)
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", dict)
    source = SessionSource(
        platform=Platform.DISCORD, chat_id="channel", user_id="user", user_name="Example"
    )
    entry = SessionEntry(
        session_id="fleet-pause-hop",
        session_key=session_key,
        created_at=datetime(2026, 1, 1),
        updated_at=datetime(2026, 1, 2),
        origin=source,
        platform=Platform.DISCORD,
        chat_type="dm",
    )
    store = _make_store(tmp_path / "hop")
    store._entries[session_key] = entry
    _threaded(store._save)
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig()
    runner.adapters = {}
    runner._get_proxy_url = lambda: None
    runner.hooks = SimpleNamespace(emit=AsyncMock())
    runner._hmwa_resolve_session = AsyncMock(
        return_value=(source, entry, entry.session_key)
    )
    runner._hmwa_open_session = AsyncMock(return_value=(False, False))
    runner._set_session_env = lambda context: {}
    runner._clear_session_env = lambda tokens: None
    runner._pinned_session_context_prompt = lambda *args, **kwargs: ""
    runner._hmwa_acquire_turn_lease = AsyncMock()
    runner._mark_durable_active_turn = AsyncMock()
    runner.session_store = store
    runner._async_session_store = SimpleNamespace(
        _store=runner.session_store,
        load_transcript=AsyncMock(return_value=list(history)),
    )
    runner._hmwa_run_session_hygiene = AsyncMock(return_value=list(history))
    runner._hmwa_first_contact_notes = AsyncMock()
    runner._voice_channel_sidecar_note = lambda *args: None
    runner._consume_pending_native_image_paths = lambda key: []
    runner._adapter_for_source = lambda source: None
    runner._bind_adapter_run_generation = lambda *args: None
    runner._set_pending_turn_sidecar_notes = lambda key, notes: None

    async def propagate_error(exc, *args):
        raise exc

    runner._hmwa_agent_error_reply = propagate_error

    defaults = TurnContext()
    display = SimpleNamespace(
        **{name: getattr(defaults, name) for name in runner._DISPLAY_TO_TURN_CTX}
    )
    display.platform_key = "discord"
    display.resolve_display_setting = lambda *args: False
    runner._run_agent_display_settings = lambda source: display
    return runner, source, entry


@pytest.mark.asyncio
async def test_flag_reaches_turn_context_and_post_turn_clear(tmp_path, monkeypatch):
    from gateway.fleet_pause import fleet_pause_verb

    session_key = "discord:fleet-pause-hop"
    runner, source, _entry = await _hop_runner(tmp_path, monkeypatch, [], session_key)
    assert _threaded(
        fleet_pause_verb(runner),
        {"op": "mark", "session_key": session_key, "note": T, "batch": B1},
    )["ok"] is True

    # Drive 1: the context hop, through the real _run_agent_inner.
    context_flags = []
    built_contexts = []
    real_build = GatewayRunner._run_agent_build_turn_context

    def _build(self, *args, **kwargs):
        flag = kwargs.get("fleet_pause_resume")
        context_flags.append(flag)
        if flag:
            # Let the REAL builder run for the flagged event, so the flag is shown to
            # reach the TurnContext itself, then stop the turn at the hop.
            built_contexts.append(real_build(self, *args, **kwargs)[0])
        raise _HopSeen

    monkeypatch.setattr(GatewayRunner, "_run_agent_build_turn_context", _build)
    runner._voice_ack_guild_for = lambda source: None
    runner._run_agent = runner._run_agent_inner
    flagged = MessageEvent(
        text="",
        source=source,
        internal=True,
        metadata={"fleet_pause_resume": True},
    )
    unflagged = MessageEvent(text="hello", source=source)
    # The flag needs an INTERNAL event: the same metadata on a user event is not it.
    user_with_metadata = MessageEvent(
        text="hello",
        source=source,
        internal=False,
        metadata={"fleet_pause_resume": True},
    )
    events = (flagged, unflagged, user_with_metadata)
    for event in events:
        with pytest.raises(_HopSeen):
            await asyncio.wait_for(
                runner._handle_message_with_agent(
                    event, source, session_key, 1
                ),
                30,
            )

    # Drive 2: the post-turn hop.
    shape_flags = []

    def _shape_hop(self, *args, **kwargs):
        shape_flags.append(kwargs.get("fleet_pause_resume"))
        raise _HopSeen

    monkeypatch.setattr(GatewayRunner, "_hmwa_shape_agent_response", _shape_hop)
    runner._run_agent = AsyncMock(
        return_value={"final_response": "done", "completed": True, "messages": []}
    )
    runner._is_session_run_current = lambda key, generation: True
    for event in events:
        with pytest.raises(_HopSeen):
            await asyncio.wait_for(
                runner._handle_message_with_agent(
                    event, source, session_key, 1
                ),
                30,
            )

    assert context_flags == [True, False, False]
    assert [built.fleet_pause_resume for built in built_contexts] == [True]
    assert shape_flags == [True, False, False]


@pytest.mark.asyncio
async def test_shutdown_restamp_never_breaks_the_drain(tmp_path, monkeypatch):
    from gateway.fleet_pause import restamp_marks_for_shutdown

    # Leg 2 (real function): a MagicMock store and no store at all both stay quiet.
    mocked, _adapter = make_restart_runner()
    mocked.session_store = MagicMock()
    await asyncio.wait_for(restamp_marks_for_shutdown(mocked), 30)
    bare = object.__new__(GatewayRunner)
    await asyncio.wait_for(restamp_marks_for_shutdown(bare), 30)

    # Leg 1: restamp first, then the pre-drain mark, then the drain.
    import gateway.fleet_pause as fleet_pause_module

    order = []

    async def _restamp(_runner):
        order.append("restamp")

    async def _pre_drain(_self, _prefix):
        order.append("pre_drain_mark")
        return []

    async def _drain(_timeout, _cron_timeout):
        order.append("drain")
        return {}, False

    runner, _adapter = make_restart_runner()
    monkeypatch.setattr(
        fleet_pause_module, "restamp_marks_for_shutdown", _restamp
    )
    monkeypatch.setattr(
        GatewayRunner, "_mark_running_sessions_resume_pending", _pre_drain
    )
    monkeypatch.setattr(runner, "_drain_active_agents", _drain)
    ctx = GatewayShutdownMixin._StopContext(deferred_count=lambda: 0)
    ctx.started_at = time.monotonic()
    await asyncio.wait_for(runner._stop_drain_active_work(5.0, ctx), 30)

    assert order == ["restamp", "pre_drain_mark", "drain"]
