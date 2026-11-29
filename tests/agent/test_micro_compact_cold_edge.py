"""Micro-compaction waits for a cold turn start in a warming human-paced session.

K2: while the keep-alives hold a prompt cache, nothing rewrites the prefix they will
replay. A human-paced session whose clock says ``warm`` therefore does not splice after
the turn; it records the pass as due and lets the next turn start run it, either at once
when the clock says ``cold`` or, whatever the clock, once one more
``compression.micro_compact`` turn interval has passed since it fell due. Machine-paced
sessions and sessions whose clock state is ``unknown`` keep today's behaviour: the pass
splices after the turn as it always has.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from agent.context_compressor import COMPRESSED_SUMMARY_METADATA_KEY, ContextCompressor
from agent.turn_finalizer import _micro_compact_after_turn
from agent.turn_preflight import PreflightGateVerdict, run_preflight_compression

LOGGER = logging.getLogger(__name__)
INTERVAL = 5


def _compressor(*, every_n: int = INTERVAL, turns_since_pass: int = 0) -> ContextCompressor:
    cc = ContextCompressor(
        model="test-model",
        threshold_percent=0.75,
        protect_first_n=1,
        protect_last_n=2,
        quiet_mode=True,
        config_context_length=40960,
        provider="test",
    )
    cc._micro_compact_enabled = True
    cc._micro_compact_every_n_turns = every_n
    cc._micro_compact_turns_since_pass = turns_since_pass
    # Stand in for the auxiliary summarizer LLM.
    cc._micro_summarize_one = lambda _text: "ROLLING SUMMARY"
    return cc


def _agent(compressor, *, platform: str, turn: int) -> SimpleNamespace:
    return SimpleNamespace(
        context_compressor=compressor,
        compression_enabled=True,
        model="test-model",
        session_id="session-1",
        platform=platform,
        _user_turn_count=turn,
        max_compression_attempts=3,
        _compression_feasibility_checked=True,
        _inflight_turn_session_id="session-1",
        _emit_status=lambda _message: None,
        _safe_print=lambda *_args: None,
        _compress_context=lambda *_args, **_kwargs: pytest.fail(
            "threshold compression must not run in these fixtures"
        ),
    )


def _conversation(exchanges: int = 6) -> list:
    messages = [{"role": "system", "content": "system prompt"}]
    for index in range(exchanges):
        messages.append({"role": "user", "content": f"question {index}"})
        messages.append({"role": "assistant", "content": f"answer {index} " + "z" * 400})
    return messages


def _markers(messages: list) -> list:
    return [m for m in messages if m.get(COMPRESSED_SUMMARY_METADATA_KEY)]


def _set_clock(monkeypatch, state: str) -> None:
    monkeypatch.setattr("agent.prompt_cache_state.cache_state", lambda _agent: state)


def _keep_warm(monkeypatch, enabled: bool) -> None:
    monkeypatch.setattr(
        "agent.prompt_cache_lifecycle.warmer.keep_warm_enabled", lambda: enabled
    )


def _session_source(monkeypatch, source: str) -> None:
    """Pin the source ``human_paced`` reads, independent of the shell that runs the suite."""
    monkeypatch.setenv("HERMES_SESSION_SOURCE", source)
    monkeypatch.delenv("HERMES_SINGLE_QUERY_SESSION", raising=False)
    monkeypatch.delenv("HERMES_SESSION_SOURCE_EXPLICIT", raising=False)


def _after_turn(agent, messages: list) -> None:
    _micro_compact_after_turn(agent, messages, "done", LOGGER, "task")


def _turn_start(agent, messages: list):
    """Drive ``run_preflight_compression`` with a request far under the threshold."""
    verdict = PreflightGateVerdict(
        action="fallthrough",
        pending_moa_prepared_request=None,
        messages=messages,
        active_system_prompt="system prompt",
        conversation_history=None,
        api_call_count=1,
        compression_attempts=0,
        final_response=None,
        failed=False,
        _turn_exit_reason=None,
        _compression_timeout_exhausted=False,
        _preflight_compression_blocked=False,
        _provider_overflow_recovery_pending=False,
        _last_preflight_pressure=None,
    )
    return run_preflight_compression(
        agent,
        verdict,
        compressor=agent.context_compressor,
        request_pressure_tokens=500,
        provider_overflow_preflight=False,
        defer_preflight=lambda _tokens: False,
        moa_prepared_request=None,
        system_message="system prompt",
        user_message="current ask",
        max_compression_attempts=3,
        effective_task_id="task",
    )


def _defer_one(monkeypatch, *, turn: int = 3):
    """One warm human-paced reply whose cadence has reached the interval: the pass is due."""
    compressor = _compressor(every_n=INTERVAL, turns_since_pass=INTERVAL - 1)
    agent = _agent(compressor, platform="cli", turn=turn)
    messages = _conversation()
    _session_source(monkeypatch, "cli")
    _keep_warm(monkeypatch, True)
    _set_clock(monkeypatch, "warm")
    _after_turn(agent, messages)
    return compressor, agent, messages


def test_warm_human_session_defers(monkeypatch):
    compressor, _agent_double, messages = _defer_one(monkeypatch)
    # The splice the pass would have made did not happen: the prefix the keep-alives replay
    # is byte-for-byte the one the turn sent.
    assert not _markers(messages)
    assert any("answer 0" in str(m.get("content")) for m in messages)
    assert compressor._micro_compact_deferred() is True

    # keep_warm off: no keep-alive holds the cache, so today's behaviour stands and the
    # pass splices after the turn even though the clock reads warm.
    _keep_warm(monkeypatch, False)
    plain = _compressor(every_n=1)
    plain_agent = _agent(plain, platform="cli", turn=3)
    plain_messages = _conversation()
    _after_turn(plain_agent, plain_messages)
    assert len(_markers(plain_messages)) == 1
    assert not any("answer 0" in str(m.get("content")) for m in plain_messages)
    assert plain._micro_compact_deferred() is False

    # An unreadable clock is not "warm": today's pass stands, and the warning names the
    # deferral that was not applied (a silent fallback would hide a broken clock).
    def _unreadable(_agent):
        raise RuntimeError("clock store unreadable")

    warnings: list = []

    class _CaptureLog:
        def warning(self, message, *args):
            warnings.append(message % args if args else message)

        def info(self, *_args, **_kwargs):
            pass

        def debug(self, *_args, **_kwargs):
            pass

    monkeypatch.setattr("agent.prompt_cache_state.cache_state", _unreadable)
    _keep_warm(monkeypatch, True)
    fallback = _compressor(every_n=1)
    fallback_agent = _agent(fallback, platform="cli", turn=3)
    fallback_messages = _conversation()
    _micro_compact_after_turn(fallback_agent, fallback_messages, "done", _CaptureLog(), "task")
    assert len(_markers(fallback_messages)) == 1
    assert any("keep-warm deferral not applied" in line for line in warnings)


def test_cold_turn_start_runs_deferred(monkeypatch):
    compressor, agent, messages = _defer_one(monkeypatch)
    assert not _markers(messages), "a warm reply must not splice before the turn start"

    agent._user_turn_count = 4
    _set_clock(monkeypatch, "cold")
    verdict = _turn_start(agent, messages)

    markers = _markers(verdict.messages)
    assert len(markers) == 1
    assert "ROLLING SUMMARY" in markers[0]["content"]
    assert not any("answer 0" in str(m.get("content")) for m in verdict.messages)
    assert compressor._micro_compact_deferred() is False


def test_warm_turn_start_keeps_deferring(monkeypatch):
    compressor, agent, messages = _defer_one(monkeypatch)

    for turn in (4, 5):
        agent._user_turn_count = turn
        _set_clock(monkeypatch, "warm")
        verdict = _turn_start(agent, messages)
        assert not _markers(verdict.messages), f"warm turn start {turn} must not splice"
        assert compressor._micro_compact_deferred() is True

    # The clock turning unknown is not cold either: still short of one interval, still due.
    agent._user_turn_count = 6
    _set_clock(monkeypatch, "unknown")
    verdict = _turn_start(agent, messages)
    assert not _markers(verdict.messages)
    assert compressor._micro_compact_deferred() is True


def test_deferral_runs_after_one_more_interval(monkeypatch):
    compressor, agent, messages = _defer_one(monkeypatch)  # due at turn 3

    # Four warm turn starts after it fell due: one short of the interval, so it stays due.
    for turn in (4, 5, 6, 7):
        agent._user_turn_count = turn
        _set_clock(monkeypatch, "warm")
        verdict = _turn_start(agent, messages)
        assert not _markers(verdict.messages), f"turn {turn}: one interval has not passed"
        assert compressor._micro_compact_deferred() is True

    # The fifth warm turn start is one full interval after it fell due: it runs whatever the clock.
    agent._user_turn_count = 8
    _set_clock(monkeypatch, "warm")
    verdict = _turn_start(agent, messages)
    assert len(_markers(verdict.messages)) == 1
    assert not any("answer 0" in str(m.get("content")) for m in verdict.messages)
    assert compressor._micro_compact_deferred() is False


def test_machine_session_unchanged(monkeypatch):
    compressor = _compressor(every_n=INTERVAL, turns_since_pass=INTERVAL - 1)
    agent = _agent(compressor, platform="subagent", turn=3)
    messages = _conversation()
    _session_source(monkeypatch, "subagent")
    _keep_warm(monkeypatch, True)
    _set_clock(monkeypatch, "warm")

    # Today's behaviour: a machine-paced session splices after the turn even while warm.
    _after_turn(agent, messages)
    assert len(_markers(messages)) == 1
    assert not any("answer 0" in str(m.get("content")) for m in messages)

    # Nothing was deferred, so the next turn start has no micro-compaction to run.
    agent._user_turn_count = 4
    verdict = _turn_start(agent, messages)
    assert len(_markers(verdict.messages)) == 1


def test_unknown_clock_unchanged(monkeypatch):
    compressor = _compressor(every_n=INTERVAL, turns_since_pass=INTERVAL - 1)
    agent = _agent(compressor, platform="cli", turn=3)
    messages = _conversation()
    _session_source(monkeypatch, "cli")
    _keep_warm(monkeypatch, True)
    _set_clock(monkeypatch, "unknown")

    # Unknown is not warm: today's pass runs after the turn.
    _after_turn(agent, messages)
    assert len(_markers(messages)) == 1
    assert not any("answer 0" in str(m.get("content")) for m in messages)

    agent._user_turn_count = 4
    verdict = _turn_start(agent, messages)
    assert len(_markers(verdict.messages)) == 1
