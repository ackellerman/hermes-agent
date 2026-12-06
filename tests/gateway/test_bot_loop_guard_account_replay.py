"""Discord account gate, owner option A, through the runner and the guard: bot asks queued during a provider
account failure are delayed, never dropped, and replay completely in FIFO order once the account works."""

from __future__ import annotations

import pytest

from tests.gateway.lgh_support import (  # noqa: F401
    BOT_A, BOT_B, PERSON, Cfg, FakeClock, admit, clock, conv, event, handed, make_runner, pump, source,
)
from gateway.session import Platform

BILLING = {"failed": True, "failure_reason": "billing", "failure_retryable": False}
OK = {"completed": True}


async def _drain(runner, clock, limit=400, step=None):
    """Pump until nothing more is handed over (advancing to each due time, max ``limit`` wakes)."""
    guard = runner._bot_loop_guard
    for _ in range(limit):
        due = guard.seconds_to_next_due()
        if due is None:
            due = 5.0  # the pump's periodic recheck
        await pump(runner, clock, advance=max(due, 0.01) if step is None else step)
        # the handed-over turn starts and ends at once
        for ev in handed(runner.adapter):
            runner._bot_loop_hold_turn_claimed(ev)
            runner._bot_loop_hold_turn_ended(ev)
        ev0 = _last.get("ev")
        if ev0 is not None and not guard.held_events(conv(runner, ev0)):
            break


_last: dict = {}


@pytest.mark.asyncio
async def test_runner_billing_failure_queues_then_success_replays_fifo(clock):
    runner = make_runner(clock, Cfg())
    first = event(BOT_A, "before the outage")
    assert await admit(runner, first) is True
    runner._hold_bot_chain_after_failure(first.source, BILLING)
    queued = [event(BOT_A, f"during {i}") for i in range(3)]
    for ev in queued:
        clock.advance(1)
        assert await admit(runner, ev) is False  # queued (the gate returns None like a drop)
    assert runner._bot_loop_guard.held_events(conv(runner, first)) == queued
    for _ in range(20):
        await pump(runner, clock, advance=1000)
    assert handed(runner.adapter) == []  # nothing handed over while the gate holds
    assert runner.adapter.notices == []  # no rate-hold notice for an account outage
    # a later successful turn in that conversation clears the gate (runner path, tracking_chains is true)
    runner._hold_bot_chain_after_failure(first.source, OK)
    _last["ev"] = first
    await _drain(runner, clock)
    assert handed(runner.adapter) == queued


@pytest.mark.asyncio
async def test_long_outage_queue_replays_completely_without_a_person(clock):
    """Twelve bot asks queued during an outage: after recovery every one is handed over, in order, without a person."""
    runner = make_runner(clock, Cfg())
    first = event(BOT_A, "before")
    assert await admit(runner, first) is True
    runner._hold_bot_chain_after_failure(first.source, BILLING)
    queued = [event(BOT_A if i % 2 else BOT_B, f"q{i}") for i in range(12)]
    for ev in queued:
        clock.advance(1)
        assert await admit(runner, ev) is False
    runner._hold_bot_chain_after_failure(first.source, OK)
    _last["ev"] = first
    await _drain(runner, clock)
    got = handed(runner.adapter)
    guard = runner._bot_loop_guard
    assert got == queued[: len(got)]  # FIFO prefix at least
    assert got == queued, f"only {len(got)}/12 replayed; paused={guard.is_paused(conv(runner, first))}"
    assert not guard.is_paused(conv(runner, first))  # a delayed backlog is not loop traffic
    assert guard.hold_level(conv(runner, first)) == 1  # and grows no backoff


@pytest.mark.asyncio
async def test_gate_set_while_a_hand_over_is_in_flight_stops_the_rest(clock):
    runner = make_runner(clock, Cfg(hold_after_messages=1))
    assert await admit(runner, event(BOT_A, "one")) is True
    rate_held = [event(BOT_A, f"r{i}") for i in range(3)]
    for ev in rate_held:
        assert await admit(runner, ev) is False
    # the first one falls due and is handed over
    await pump(runner, clock, advance=16)
    assert handed(runner.adapter) == rate_held[:1]
    runner._bot_loop_hold_turn_claimed(rate_held[0])
    # its turn fails on billing; then the slot is released
    runner._hold_bot_chain_after_failure(rate_held[0].source, BILLING)
    runner._bot_loop_hold_turn_ended(rate_held[0])
    for _ in range(30):
        await pump(runner, clock, advance=1000)
    assert handed(runner.adapter) == rate_held[:1]  # the rest wait for the gate
    assert runner._bot_loop_guard.held_events(conv(runner, rate_held[0])) == rate_held[1:]
    # a person writes: gate ends, the rest go in order
    person = event(PERSON, "carry on", is_bot=False)
    runner._bot_loop_human_seen(person.source, person.text)
    for _ in range(10):
        await pump(runner, clock, advance=1)
        for ev in handed(runner.adapter):
            runner._bot_loop_hold_turn_claimed(ev)
            runner._bot_loop_hold_turn_ended(ev)
    assert handed(runner.adapter) == rate_held


@pytest.mark.asyncio
async def test_person_released_entries_wait_if_the_gate_returns(clock):
    runner = make_runner(clock, Cfg(hold_after_messages=1))
    guard = runner._bot_loop_guard
    assert await admit(runner, event(BOT_A, "one")) is True
    held = event(BOT_A, "two")
    assert await admit(runner, held) is False
    runner._bot_loop_human_seen(source(PERSON, is_bot=False), "hi")  # person-released
    guard.settle_turn(conv(runner, held), BILLING)  # a turn that was still running fails afterwards
    for _ in range(5):
        await pump(runner, clock, advance=100)
    assert handed(runner.adapter) == []
    assert guard.seconds_to_next_due() is None


@pytest.mark.asyncio
async def test_idle_sweep_from_other_conversation_keeps_gate_and_queue(clock):
    runner = make_runner(clock, Cfg())
    guard = runner._bot_loop_guard
    first = event(BOT_A, "before")
    assert await admit(runner, first) is True
    runner._hold_bot_chain_after_failure(first.source, BILLING)
    q = event(BOT_A, "queued")
    assert await admit(runner, q) is False
    # much later traffic in another conversation drives every sweep path
    for i in range(5):
        clock.advance(10_000)
        assert await admit(runner, event(BOT_B, f"other {i}", chat="999")) is True
    assert guard.held_events(conv(runner, first)) == [q]
    for _ in range(5):
        await pump(runner, clock, advance=1000)
    assert q not in handed(runner.adapter)
    # a timer on another conversation does not make the gated one due
    due = guard.seconds_to_next_due()
    assert due is None or due >= 0


@pytest.mark.asyncio
async def test_timed_reset_then_replay_and_fresh_chain(clock, monkeypatch):
    import time as _time
    runner = make_runner(clock, Cfg())
    guard = runner._bot_loop_guard
    first = event(BOT_A, "before")
    assert await admit(runner, first) is True
    wall = [1_000_000.0]
    monkeypatch.setattr(_time, "time", lambda: wall[0])
    runner._hold_bot_chain_after_failure(first.source, {**BILLING, "failure_resets_at": wall[0] + 120})
    q = [event(BOT_A, f"q{i}") for i in range(2)]
    for ev in q:
        assert await admit(runner, ev) is False
    due = guard.seconds_to_next_due()
    assert due is not None and 119 <= due <= 120.5
    await pump(runner, clock, advance=60)
    assert handed(runner.adapter) == []
    _last["ev"] = first
    await _drain(runner, clock)
    assert handed(runner.adapter) == q
    # after the reset a new bot message is admitted normally
    assert await admit(runner, event(BOT_A, "fresh after reset")) is True


@pytest.mark.asyncio
async def test_duplicate_of_failed_ask_during_outage_is_dropped_not_queued(clock):
    """Observation: the account check comes after the duplicate check in hold_admit."""
    runner = make_runner(clock, Cfg())
    guard = runner._bot_loop_guard
    first = event(BOT_A, "same ask")
    assert await admit(runner, first) is True
    runner._hold_bot_chain_after_failure(first.source, BILLING)
    again = event(BOT_A, "same ask")
    verdict = guard.hold_admit(conv(runner, again), "boba", again)
    print("verdict for a re-ask of the failed ask during the outage:", verdict)
    assert verdict == "duplicate"


@pytest.mark.asyncio
async def test_telegram_keeps_upstream_suppression_through_the_runner(clock):
    runner = make_runner(clock, Cfg())
    tg = event(BOT_A, "hello", platform=Platform.TELEGRAM)
    assert runner._admit_bot_chain(tg) is True
    runner._hold_bot_chain_after_failure(tg.source, BILLING)
    assert runner._admit_bot_chain(event(BOT_A, "again", platform=Platform.TELEGRAM)) is False
    assert runner._bot_loop_guard.held_events(conv(runner, tg)) == []  # not queued
