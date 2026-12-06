"""The two offload levels of the ``ctxpkg`` engine (context store, step 9).

``ctxpkg.offload_tokens`` (50,000) is the cold-edge floor: the host's cache edge compacts an idle chat whose last
prompt is at least half of ``compressor.threshold_tokens``, so in an interactive session the engine reports
``min(host trigger, 2 x offload_tokens)`` = 100,000 through the ``threshold_tokens`` property. On a warm cache
the engine itself compacts only from the warm figure, ``min(host trigger, 200,000)``: ``should_compress_info``
and the anti-thrash verdict inside ``update_from_response`` both read that figure.

Host triggers 500,000 and 300,000, set through the host's own ``_build_context_engine``; the live order is
``apply_compression_settings``, ``update_model``, ``on_session_start``, then ``update_model`` again.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import agent.context_compressor as compressor_module
import hermes_cli.config as config_module
from agent import auxiliary_client
from agent.agent_init import _build_context_engine, _parse_compression_config
from agent.context_compressor import ContextCompressor
from agent.prompt_cache_lifecycle import edge
from agent.turn_preflight import PreflightGateVerdict, compress_after_tool_results, run_preflight_compression
from plugins.context_engine.ctxpkg import store as store_module

SESSION = "20260101_000000_aaaaaaaa"
WINDOW = 1_000_000
HOST_TRIGGERS = (500_000, 300_000)


class _Compacted(Exception):
    """Raised by the stand-in ``_compress_context``: the gate decided to compact."""


@pytest.fixture(autouse=True)
def _pinned(tmp_path, monkeypatch):
    for name in ("HERMES_SESSION_SOURCE", "HERMES_SINGLE_QUERY_SESSION", "HERMES_SESSION_SOURCE_EXPLICIT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(store_module, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(config_module, "load_config_readonly", dict)
    monkeypatch.setattr(auxiliary_client, "call_llm", _fake_llm)
    monkeypatch.setattr(compressor_module, "call_llm", _fake_llm)


def _fake_llm(**kwargs):
    prompt = kwargs["messages"][0]["content"]
    if "one-line summaries" in prompt:
        refs = [line[4:].strip() for line in prompt.splitlines() if line.startswith("### ep-")]
        text = "\n".join(f"{ref}: did the step and passed" for ref in refs)
    else:
        text = "goal: ship step 9. next: run the tests."
    return SimpleNamespace(choices=[SimpleNamespace(message={"content": text})])


def _host_agent(engine=None):
    return SimpleNamespace(
        model="ctxpkg-test-model", base_url="https://example.invalid/v1", api_key="test-key-1234567890",
        provider="anthropic", api_mode="chat_completions", quiet_mode=True, max_tokens=None, session_id=SESSION,
        context_compressor=engine, _compression_threshold_autoraised=None, compression_enabled=True,
        platform="discord", tools=None, _user_turn_count=3, max_compression_attempts=3,
        _compression_feasibility_checked=True, _inflight_turn_session_id=SESSION, _usage_anchor=None,
        _emit_status=lambda _message: None, _safe_print=lambda *_args: None,
        _warn_context_overflow_blocked=lambda *_args: None,
    )


def _built(host_trigger, context_length=WINDOW):
    """The engine as the host builds it: ``apply_compression_settings`` then ``update_model``."""
    agent = _host_agent()
    config = {"context": {"engine": "ctxpkg"},
              "compression": {"threshold": 0.90, "threshold_tokens": host_trigger, "protect_first_n": 3,
                              "protect_last_n": 20, "proactive_prune_tokens": 0, "target_ratio": 0.20}}
    cs = _parse_compression_config(agent, config)
    with patch("agent.model_metadata.get_model_context_length", return_value=context_length):
        _build_context_engine(agent, config, cs, [], context_length, None)
    engine = agent.context_compressor
    assert engine.name == "ctxpkg"
    return agent, engine


def _update_model(engine, context_length=WINDOW):
    engine.update_model(model="ctxpkg-test-model", context_length=context_length,
                        base_url="https://example.invalid/v1", api_key="test-key-1234567890",
                        provider="anthropic", api_mode="chat_completions")


def _live(host_trigger, platform="discord"):
    """The live order: build, ``on_session_start``, then ``update_model`` again."""
    agent, engine = _built(host_trigger)
    engine.on_session_start(SESSION, platform=platform)
    _update_model(engine)
    return agent, engine


def _gate(agent, tokens):
    agent.context_compressor.last_prompt_tokens = tokens
    return edge._session_gate(agent)


def _msg(role, text=None, tool_calls=None, tool_call_id=None):
    message = {"role": role}
    if text is not None:
        message["content"] = text
    if tool_calls:
        message["tool_calls"] = tool_calls
    if tool_call_id is not None:
        message["tool_call_id"] = tool_call_id
    return message


def _transcript(turns, size=300):
    rows = [_msg("system", "You are a test driver.")]
    for index in range(1, turns + 1):
        rows.append(_msg("user", f"turn {index}: please run the step {index} check"))
        for round_index in range(2):
            call_id = f"c{index}-{round_index}"
            rows.append(_msg("assistant", None, [{"id": call_id, "type": "function", "function": {
                "name": "terminal", "arguments": json.dumps({"command": f"cmd {index} {round_index}"})}}]))
            rows.append(_msg("tool", f"result {index}-{round_index} " + "y" * size, tool_call_id=call_id))
        rows.append(_msg("assistant", f"answer {index}: done"))
    return rows


def _usage(prompt_tokens):
    return {"prompt_tokens": prompt_tokens, "completion_tokens": 500, "total_tokens": prompt_tokens + 500}


# ── the reported level: the cold edge fires from 50,000 ──────────────────────

@pytest.mark.parametrize("host_trigger", HOST_TRIGGERS)
def test_the_edge_gate_is_small_context_at_40000_and_not_at_60000(host_trigger):
    agent, engine = _live(host_trigger)

    assert engine.threshold_tokens == 100_000
    assert _gate(agent, 40_000) == "small_context"
    assert _gate(agent, 49_999) == "small_context"
    assert _gate(agent, 50_000) is None
    assert _gate(agent, 60_000) is None, "60,000 tokens does not reach the cold edge"


@pytest.mark.parametrize("host_trigger", HOST_TRIGGERS)
def test_before_on_session_start_the_getter_is_the_hosts_value(host_trigger):
    agent, engine = _built(host_trigger)

    assert engine.scope_interactive is None
    assert engine.threshold_tokens == host_trigger
    assert _gate(agent, 60_000) == "small_context", "before the scope is known the host's trigger stands"
    engine.on_session_start(SESSION, platform="discord")
    assert engine.threshold_tokens == 100_000


@pytest.mark.parametrize("host_trigger", HOST_TRIGGERS)
def test_update_model_after_on_session_start_leaves_100000(host_trigger):
    agent, engine = _live(host_trigger)

    for context_length in (WINDOW, 800_000, 2_000_000):
        _update_model(engine, context_length)
        assert engine.threshold_tokens == 100_000, f"update_model({context_length}) moved the reported level"
        assert _gate(agent, 40_000) == "small_context" and _gate(agent, 60_000) is None
    # the host's own value is still underneath: it is what a machine-paced session reads
    _update_model(engine, WINDOW)
    assert ContextCompressor.threshold_tokens.fget(engine) == host_trigger
    engine._apply_threshold_tokens_cap()
    assert engine.threshold_tokens == 100_000


def test_assigning_a_lower_value_reads_that_value():
    """The aux ceiling (``agent/conversation_compression.py``) assigns the attribute: the setter stores it."""
    _agent, engine = _live(500_000)

    engine.threshold_tokens = 80_000
    assert engine.threshold_tokens == 80_000
    engine.threshold_tokens = 150_000
    assert engine.threshold_tokens == 100_000, "a value between the two levels reads the reported 100,000"
    assert engine._threshold_tokens == 150_000, "the setter stores as the base does"


def test_a_host_trigger_below_the_levels_is_never_raised():
    _agent, engine = _built(60_000, context_length=200_000)
    engine.on_session_start(SESSION, platform="discord")

    assert engine.threshold_tokens == 60_000
    assert engine.should_compress(59_999) is False and engine.should_compress(60_000) is True


def test_a_machine_paced_session_reads_the_hosts_value():
    agent, engine = _live(500_000, platform="cron")

    assert engine.threshold_tokens == 500_000
    assert engine.should_compress(250_000) is False and engine.should_compress(500_000) is True
    engine.update_from_response(_usage(120_000))
    assert engine.threshold_tokens == 500_000
    agent.platform = "cron"
    assert _gate(agent, 60_000) == "machine_paced"


def test_offload_tokens_is_a_setting(monkeypatch):
    from plugins.context_engine.ctxpkg.compaction import load_settings

    assert load_settings().offload_tokens == 50_000
    monkeypatch.setattr(config_module, "load_config_readonly", lambda: {"ctxpkg": {"offload_tokens": "lots"}})
    assert load_settings().offload_tokens == 50_000
    monkeypatch.setattr(config_module, "load_config_readonly", lambda: {"ctxpkg": {"offload_tokens": 30_000}})
    assert load_settings().offload_tokens == 30_000
    agent, engine = _live(500_000)
    assert engine.threshold_tokens == 60_000
    assert _gate(agent, 29_999) == "small_context" and _gate(agent, 30_000) is None
    assert engine.should_compress(150_000) is False and engine.should_compress(200_000) is True


def test_the_tail_budget_is_recomputed_when_the_scope_becomes_known():
    _agent, engine = _built(500_000)
    before = engine.tail_token_budget
    engine._tail_token_budget = 123

    engine.on_session_start(SESSION, platform="discord")

    assert engine.tail_token_budget != 123
    assert 0 < engine.tail_token_budget <= before


# ── the warm level: the engine's own trigger is 200,000 ──────────────────────

@pytest.mark.parametrize("host_trigger", HOST_TRIGGERS)
def test_should_compress_holds_until_the_warm_cap(host_trigger):
    _agent, engine = _live(host_trigger)

    assert engine.should_compress(100_000) is False
    assert engine.should_compress(150_000) is False
    assert engine.should_compress_info(150_000) == (False, None)
    assert engine.should_compress(199_999) is False
    assert engine.should_compress(200_000) is True
    assert engine.should_compress_info(200_000) == (True, None)
    engine.last_prompt_tokens = 150_000
    assert engine.should_compress() is False
    engine.last_prompt_tokens = 210_000
    assert engine.should_compress() is True
    assert engine.threshold_tokens == 100_000, "the warm figure leaked out of the wrapper"


def test_a_cooldown_still_blocks_at_the_warm_cap(monkeypatch):
    _agent, engine = _live(500_000)
    monkeypatch.setattr(engine, "_automatic_compression_blocked", lambda **_kwargs: True)
    monkeypatch.setattr(engine, "_compression_block_reason", lambda **_kwargs: "cooldown:30")

    assert engine.should_compress_info(150_000) == (False, None)
    assert engine.should_compress_info(210_000) == (False, "cooldown:30")


def _preflight_verdict(messages):
    return PreflightGateVerdict(
        action="fallthrough", pending_moa_prepared_request=None, messages=messages,
        active_system_prompt="system prompt", conversation_history=None, api_call_count=1,
        compression_attempts=0, final_response=None, failed=False, _turn_exit_reason=None,
        _compression_timeout_exhausted=False, _preflight_compression_blocked=False,
        _provider_overflow_recovery_pending=False, _last_preflight_pressure=None,
    )


def _turn_start(agent, messages, tokens):
    return run_preflight_compression(
        agent, _preflight_verdict(messages), compressor=agent.context_compressor,
        request_pressure_tokens=tokens, provider_overflow_preflight=False, defer_preflight=lambda _tokens: False,
        moa_prepared_request=None, system_message="system prompt", user_message="current ask",
        max_compression_attempts=3, effective_task_id="task",
    )


def _post_tool(agent, messages, tokens):
    agent.context_compressor.last_prompt_tokens = tokens
    return compress_after_tool_results(
        agent, messages=messages, system_message="system prompt", user_message="current ask",
        active_system_prompt="system prompt", conversation_history=None, compression_attempts=0,
        max_compression_attempts=3, effective_task_id="task", final_response=None, turn_exit_reason=None,
        current_turn_user_idx=1,
    )


def _refuse(*_args, **_kwargs):
    raise _Compacted()


@pytest.mark.parametrize("host_trigger", HOST_TRIGGERS)
def test_the_turn_start_and_post_tool_gates_do_not_compact_a_warm_150000_token_transcript(host_trigger):
    agent, engine = _live(host_trigger)
    agent.context_compressor = engine
    agent._compress_context = _refuse
    messages = _transcript(6)

    verdict = _turn_start(agent, list(messages), 150_000)
    assert verdict.messages == messages and verdict.compression_attempts == 0
    after = _post_tool(agent, list(messages), 150_000)
    assert after.messages == messages and after.compression_attempts == 0 and after.end_turn is False

    # the same gates at the warm cap do compact: the stand-in is reached
    with pytest.raises(_Compacted):
        _turn_start(agent, list(messages), 200_000)
    with pytest.raises(_Compacted):
        _post_tool(agent, list(messages), 200_000)


# ── the cold offload and the strike ──────────────────────────────────────────

def _compact(engine, turns=14):
    """One committed episode compaction of a transcript the provider last counted at 60,000 tokens."""
    before = len(engine.store.refs())
    result = engine.compress(_transcript(turns), current_tokens=60_000)
    assert len(engine.store.refs()) > before, "the compaction wrote no episode"
    # what the host's commit does next (``agent/conversation_compression.py``): it arms the real-usage verdict
    engine.record_completed_compaction()
    assert engine._verify_compaction_cleared_threshold is True
    return result


def test_compress_on_a_60000_token_transcript_writes_at_least_one_episode():
    _agent, engine = _live(500_000)
    transcript = _transcript(14)

    result = engine.compress(transcript, current_tokens=60_000)

    assert len(result) < len(transcript)
    assert len(engine.store.refs()) >= 1


@pytest.mark.parametrize("host_trigger", HOST_TRIGGERS)
def test_a_prompt_between_the_levels_after_an_offload_is_no_strike(host_trigger):
    _agent, engine = _live(host_trigger)

    for attempt in (1, 2):
        _compact(engine)
        engine.update_from_response(_usage(120_000))        # the host's entry for real usage
        assert engine._ineffective_compression_count == 0, f"a strike after compaction {attempt}"
        assert engine.should_compress(150_000) is False
        assert engine.should_compress_info(200_000) == (True, None), f"the warm cap is blocked after {attempt}"
    assert engine.threshold_tokens == 100_000


def test_a_reading_between_the_levels_clears_an_earlier_strike():
    _agent, engine = _live(500_000)
    _compact(engine)
    engine.update_from_response(_usage(210_000))
    assert engine._ineffective_compression_count == 1

    engine.update_from_response(_usage(150_000))

    assert engine._ineffective_compression_count == 0


@pytest.mark.parametrize("host_trigger", HOST_TRIGGERS)
def test_two_compactions_that_leave_210000_report_ineffective_as_the_built_in_does(host_trigger):
    _agent, engine = _live(host_trigger)

    _compact(engine)
    engine.update_from_response(_usage(210_000))
    assert engine._ineffective_compression_count == 1
    assert engine.should_compress_info(210_000) == (True, None), "one strike must not block"
    _compact(engine)
    engine.update_from_response(_usage(210_000))

    assert engine._ineffective_compression_count == 2
    assert engine.should_compress_info(210_000) == (False, "ineffective")
    assert engine.should_compress(210_000) is False
    assert engine.should_compress_info(150_000) == (False, None)
