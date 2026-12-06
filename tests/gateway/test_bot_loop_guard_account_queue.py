"""Discord account gate (owner decision, option A): during a provider account failure an otherwise admissible bot
message is queued FIFO, not dropped; nothing in the queue is handed over while the gate holds; recovery replays it in
order. Other platforms keep upstream's suppression (``chain_admit`` -> ``held``).

Guard-level, against the fake clock the guard reads (``deadline_clock`` in production).
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace

from gateway.bot_loop_guard import BotLoopGuard, BotLoopGuardSettings

CONV = ("discord", "thread-1")
SEAT = "boba"
BOT = "1476257859233644656"
_IDS = itertools.count(1)


class _Clock:
    def __init__(self) -> None:
        self.t = 10_000.0

    def __call__(self) -> float:
        return self.t


def _guard(clock, **fields):
    settings = BotLoopGuardSettings(**fields)
    return BotLoopGuard(settings=lambda: settings, clock=clock)


def _event(text: str):
    n = next(_IDS)
    source = SimpleNamespace(platform=SimpleNamespace(value="discord"), chat_id="thread-1", user_id=BOT,
                             user_name="peer", guild_id="g", is_bot=True)
    return SimpleNamespace(text=text, message_id=f"m{n}", source=source)


_BILLING = {"failed": True, "failure_reason": "billing", "failure_retryable": False}


def _take(guard, clock, *, step: float = 1.0):
    """Hand over whatever is due now (the pump's view: no running turn); the turn then starts and ends."""
    taken = guard.take_due(CONV, lambda entry: True)
    if taken is None:
        return None
    entry = taken[0]
    guard.hand_over_done(CONV, entry)
    guard.turn_claimed(SEAT, entry.event)
    guard.turn_ended(SEAT, entry.event)
    clock.t += step
    return entry.event


def test_account_failure_queues_discord_bot_messages_and_hands_nothing_over():
    clock = _Clock()
    guard = _guard(clock)
    first = _event("before the outage")
    assert guard.hold_admit(CONV, SEAT, first) == "ok"
    guard.settle_turn(CONV, _BILLING)  # the turn it started failed on billing: the account gate holds

    arrivals = [_event(f"during the outage {i}") for i in range(3)]
    for ev in arrivals:
        clock.t += 1
        assert guard.hold_admit(CONV, SEAT, ev) == "held"  # queued, not dropped
    assert guard.held_events(CONV) == arrivals
    assert guard.drain_jobs() == []  # no "too many too fast" hold notice for an account outage

    clock.t += 10_000  # far past every backoff timer: the gate, not the pace, is what holds them
    assert guard.take_due(CONV, lambda entry: True) is None
    assert guard.seconds_to_next_due() is None  # an indefinite gate schedules no wake-up
    assert guard.held_events(CONV) == arrivals


def test_recovery_replays_the_queue_in_order():
    clock = _Clock()
    guard = _guard(clock)
    guard.hold_admit(CONV, SEAT, _event("before"))
    guard.settle_turn(CONV, _BILLING)
    arrivals = [_event(f"queued {i}") for i in range(3)]
    for ev in arrivals:
        assert guard.hold_admit(CONV, SEAT, ev) == "held"
    clock.t += 30

    guard.settle_turn(CONV, {"completed": True})  # a turn succeeded: the account works again
    replayed = []
    for _ in range(200):
        due = guard.seconds_to_next_due()
        if due is None:
            break
        clock.t += due
        ev = _take(guard, clock)
        if ev is not None:
            replayed.append(ev)
    assert replayed == arrivals  # FIFO, every one, none dropped


def test_already_rate_held_entries_wait_for_the_gate_too_and_a_person_releases_both():
    clock = _Clock()
    guard = _guard(clock, hold_after_messages=1)
    assert guard.hold_admit(CONV, SEAT, _event("one")) == "ok"
    rate_held = _event("two")
    assert guard.hold_admit(CONV, SEAT, rate_held) == "held"  # the moving-window hold
    guard.settle_turn(CONV, _BILLING)
    account_held = _event("three")
    assert guard.hold_admit(CONV, SEAT, account_held) == "held"

    clock.t += 10_000
    assert guard.take_due(CONV, lambda entry: True) is None  # the earlier, rate-held entry waits as well

    discarded, released = guard.human_seen(CONV, "go ahead")  # a person writes: the gate ends, both go in order
    assert (discarded, released) == ([], 2)
    assert _take(guard, clock) is rate_held
    assert _take(guard, clock) is account_held


def test_a_limit_with_a_reset_time_queues_until_the_reset_then_replays():
    clock = _Clock()
    guard = _guard(clock)
    import time as _time

    guard.hold_admit(CONV, SEAT, _event("before"))
    guard.settle_turn(CONV, {**_BILLING, "failure_resets_at": _time.time() + 600})
    queued = _event("queued")
    assert guard.hold_admit(CONV, SEAT, queued) == "held"
    due = guard.seconds_to_next_due()
    assert due is not None and 590 <= due <= 600  # the pump wakes at the reset, not before
    clock.t += 300
    assert guard.take_due(CONV, lambda entry: True) is None
    clock.t += 301
    assert _take(guard, clock) is queued


def test_idle_sweeps_keep_an_indefinite_gate():
    clock = _Clock()
    guard = _guard(clock)
    guard.hold_admit(CONV, SEAT, _event("before"))
    guard.settle_turn(CONV, _BILLING)
    clock.t += 100_000  # far beyond cooldown_seconds: an idle chain would be swept and rebuilt
    later = _event("much later")
    assert guard.hold_admit(CONV, SEAT, later) == "held"
    clock.t += 100_000
    assert guard.take_due(CONV, lambda entry: True) is None


def test_stop_discards_the_account_queue():
    clock = _Clock()
    guard = _guard(clock)
    guard.hold_admit(CONV, SEAT, _event("before"))
    guard.settle_turn(CONV, _BILLING)
    queued = [_event("a"), _event("b")]
    for ev in queued:
        guard.hold_admit(CONV, SEAT, ev)
    discarded, released = guard.human_seen(CONV, "/stop")
    assert [entry.event for entry in discarded] == queued and released == 0
    assert guard.held_events(CONV) == []


def test_other_platforms_keep_upstream_suppression():
    clock = _Clock()
    guard = _guard(clock)
    conv = ("telegram", "group")
    assert guard.chain_admit(conv, BOT, "hello", is_bot=True) == (True, "ok")
    guard.settle_turn(conv, _BILLING)
    assert guard.chain_admit(conv, BOT, "again", is_bot=True) == (False, "held")
    assert guard.chain_admit(conv, "person", "hi", is_bot=False) == (True, "human")
    assert guard.chain_admit(conv, BOT, "after the person", is_bot=True) == (True, "ok")


def test_disabled_guard_ignores_the_gate():
    clock = _Clock()
    guard = _guard(clock, enabled=False)
    guard.settle_turn(CONV, _BILLING)
    assert guard.hold_admit(CONV, SEAT, _event("x")) == "disabled"
