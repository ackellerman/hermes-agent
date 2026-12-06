"""The native net under the episode compaction (context store, step 10).

When the episode path fails, or has nothing to cut while the prompt is at or over the warm cap, the engine falls
through to the built-in summary compaction and records one ``native_fallback`` event. A no-op under the warm
cap stands, and a cancellation is never swallowed.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest

import agent.context_compressor as compressor_module
import hermes_cli.config as config_module
from agent import auxiliary_client
from agent.auxiliary_client import AuxiliaryExplicitCancellation
from agent.context_compressor import ContextCompressor
from plugins.context_engine.ctxpkg import CtxpkgEngine
from plugins.context_engine.ctxpkg import store as store_module
from plugins.context_engine.ctxpkg.store import EpisodeStore

SESSION = "20260101_000000_aaaaaaaa"


class _Llm:
    """Stand-in for both call sites of the summariser; counts its calls and can be told to fail."""

    def __init__(self):
        self.calls: list[str] = []
        self.fail = False

    def __call__(self, **kwargs):
        prompt = kwargs["messages"][0]["content"]
        self.calls.append(prompt)
        if self.fail:
            raise RuntimeError("the summariser is down")
        if "one-line summaries" in prompt:
            refs = [line[4:].strip() for line in prompt.splitlines() if line.startswith("### ep-")]
            text = "\n".join(f"{ref}: did the step and passed" for ref in refs)
        else:
            text = "## Summary\nThe earlier turns ran the checks and they passed. Next: carry on."
        return SimpleNamespace(choices=[SimpleNamespace(message={"content": text})])


@pytest.fixture
def llm(tmp_path, monkeypatch):
    for name in ("HERMES_SESSION_SOURCE", "HERMES_SINGLE_QUERY_SESSION", "HERMES_SESSION_SOURCE_EXPLICIT"):
        monkeypatch.delenv(name, raising=False)
    fake = _Llm()
    monkeypatch.setattr(store_module, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(config_module, "load_config_readonly", dict)
    monkeypatch.setattr(auxiliary_client, "call_llm", fake)
    monkeypatch.setattr(compressor_module, "call_llm", fake)
    return fake


def _engine(platform="discord"):
    """An interactive engine whose host trigger is 500,000: reported level 100,000, warm figure 200,000."""
    engine = CtxpkgEngine(model="test-model")
    engine._config_context_length = 1_000_000
    engine.quiet_mode = True
    engine.protect_first_n = 3
    engine.protect_last_n = 20
    engine._threshold_tokens = 500_000
    if platform:
        engine.on_session_start(SESSION, platform=platform)
    else:
        engine._session_id = SESSION
    return engine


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


def _talk(turns, chars):
    """Plain question-and-answer turns of *chars* characters each: nothing for a prune to shorten."""
    rows = [_msg("system", "You are a test driver.")]
    for index in range(1, turns + 1):
        rows.append(_msg("user", f"question {index}: " + "q" * 40))
        rows.append(_msg("assistant", f"answer {index}: " + ("word " * (chars // 5))))
    return rows


def _events(tmp_path):
    path = tmp_path / "ctxpkg" / "index.db"
    if not path.exists():
        return []
    with closing(sqlite3.connect(str(path))) as connection:
        return connection.execute("SELECT action, session_id, reason, entry_id, detail FROM events"
                                  " WHERE action='native_fallback' ORDER BY id").fetchall()


def _valid(messages):
    """A list a provider accepts: known roles, and every tool result answers a call made before it."""
    called: set[str] = set()
    for message in messages:
        assert message.get("role") in ("system", "user", "assistant", "tool")
        for call in message.get("tool_calls") or []:
            called.add(call["id"])
        if message.get("role") == "tool":
            assert message.get("tool_call_id") in called, "a tool result lost its call"
    return True


def _spy_builtin(monkeypatch):
    calls = []
    real = ContextCompressor.compress

    def compress(self, messages, *args, **kwargs):
        calls.append(len(messages))
        return real(self, messages, *args, **kwargs)

    monkeypatch.setattr(ContextCompressor, "compress", compress)
    return calls


def _break_write(monkeypatch):
    def write_episode(self, *args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(EpisodeStore, "write_episode", write_episode)


# ── a failed episode compaction falls through ────────────────────────────────

def test_with_the_summariser_and_write_episode_both_raising_compress_returns_a_shorter_valid_list(
        llm, tmp_path, monkeypatch):
    engine = _engine()
    builtin = _spy_builtin(monkeypatch)
    _break_write(monkeypatch)
    llm.fail = True
    transcript = _transcript(14)

    result = engine.compress(list(transcript), current_tokens=210_000)

    assert len(result) < len(transcript) and _valid(result)
    assert result[0]["role"] == "system" and result[0]["content"].startswith(transcript[0]["content"])
    assert builtin == [len(transcript)], "the built-in compaction ran once, on the input"
    (action, session, reason, entry_id, detail), = _events(tmp_path)
    assert (action, session, entry_id) == ("native_fallback", SESSION, None)
    assert reason == "episode_error:OSError"
    assert json.loads(detail) == {"lineage": SESSION, "tokens": 210_000}
    assert not list((tmp_path / "ctxpkg" / SESSION).glob("ep-*.md"))


def test_any_error_of_the_episode_path_falls_through_and_the_summary_is_called(llm, tmp_path, monkeypatch):
    engine = _engine()
    builtin = _spy_builtin(monkeypatch)
    monkeypatch.setattr(engine, "_episodes_for_span",
                        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("segmenter bug")))
    transcript = _transcript(14)

    result = engine.compress(list(transcript), current_tokens=60_000)

    assert len(result) < len(transcript) and _valid(result)
    assert builtin == [len(transcript)]
    assert [prompt for prompt in llm.calls if "one-line summaries" not in prompt], "the built-in summary was not asked"
    assert [row[2] for row in _events(tmp_path)] == ["episode_error:ValueError"]


def test_an_episode_compaction_that_works_writes_no_fallback_event(llm, tmp_path, monkeypatch):
    engine = _engine()
    builtin = _spy_builtin(monkeypatch)
    transcript = _transcript(14)

    result = engine.compress(list(transcript), current_tokens=210_000)

    assert len(result) < len(transcript) and engine.store.refs()
    assert builtin == [] and _events(tmp_path) == []


def test_a_fallback_whose_event_cannot_be_written_still_compacts(llm, tmp_path, monkeypatch):
    engine = _engine()
    _break_write(monkeypatch)
    (tmp_path / "ctxpkg").mkdir(parents=True, exist_ok=True)
    (tmp_path / "ctxpkg" / "index.db").write_bytes(b"this is not a sqlite database\n" * 200)
    transcript = _transcript(14)

    result = engine.compress(list(transcript), current_tokens=210_000)

    assert len(result) < len(transcript) and _valid(result)


# ── a no-op ──────────────────────────────────────────────────────────────────

def _no_window():
    """Three rows the head and the tail hold between them: nothing to cut, a structural no-op."""
    return [_msg("system", "You are a test driver."), _msg("user", "hello, are you there?"),
            _msg("assistant", "yes: tell me the first step")]


def test_a_no_op_at_60000_tokens_returns_the_input_calls_no_summary_and_writes_no_event(llm, tmp_path, monkeypatch):
    engine = _engine()
    builtin = _spy_builtin(monkeypatch)
    transcript = _no_window()

    result = engine.compress(list(transcript), current_tokens=60_000)

    assert result == transcript
    assert llm.calls == [] and builtin == [] and _events(tmp_path) == []
    # one token under the warm cap still stands
    engine._structural_no_op_backoff_until = 0.0
    assert engine.compress(list(transcript), current_tokens=199_999) == transcript
    assert builtin == [] and _events(tmp_path) == []


def test_a_no_op_at_the_warm_cap_goes_to_the_built_in_and_writes_one_event(llm, tmp_path, monkeypatch):
    engine = _engine()
    builtin = _spy_builtin(monkeypatch)
    transcript = _no_window()

    result = engine.compress(list(transcript), current_tokens=200_000)

    assert builtin == [len(transcript)]
    assert _valid(result)
    (_action, session, reason, _entry, detail), = _events(tmp_path)
    assert session == SESSION and reason in ("no_op:no_compressible_window", "no_op:no_episode_in_span")
    assert json.loads(detail)["tokens"] == 200_000
    # with no figure passed, the last real prompt decides
    engine.last_prompt_tokens = 150_000
    engine.compress(list(transcript))
    assert len(builtin) == 1 and len(_events(tmp_path)) == 1
    assert engine._pressure_tokens(None) == 150_000 and engine._pressure_tokens(7) == 7


# ── a cancellation is not an error ───────────────────────────────────────────

def test_a_cancelled_attempt_still_raises_the_cancellation(llm, tmp_path, monkeypatch):
    engine = _engine()
    builtin = _spy_builtin(monkeypatch)

    def abandoned():
        raise AuxiliaryExplicitCancellation()

    monkeypatch.setattr(engine, "_fail_if_abandoned", abandoned)

    with pytest.raises(AuxiliaryExplicitCancellation):
        engine.compress(_transcript(14), current_tokens=210_000)

    assert builtin == [] and _events(tmp_path) == []
    assert not list((tmp_path / "ctxpkg" / SESSION).glob("ep-*.md"))


def test_a_stale_attempt_still_raises(llm, tmp_path, monkeypatch):
    from agent import conversation_compression

    engine = _engine()
    builtin = _spy_builtin(monkeypatch)
    monkeypatch.setattr(conversation_compression, "_caller_attempt_is_current", lambda _compressor: False)

    with pytest.raises(AuxiliaryExplicitCancellation):
        engine.compress(_transcript(14), current_tokens=210_000)

    assert builtin == [] and _events(tmp_path) == []


# ── the strike and the net ───────────────────────────────────────────────────

@pytest.mark.parametrize("strikes", [0, 1])
def test_with_one_strike_recorded_the_net_still_calls_the_summary_for_a_middle_of_15000_tokens(
        llm, tmp_path, monkeypatch, strikes):
    engine = _engine()
    _break_write(monkeypatch)
    engine._record_ineffective_compression_verdict(strikes)
    seen = []
    real_skip = ContextCompressor._feasibility_skip

    def feasibility_skip(self, telemetry, turns, start, end):
        skipped = real_skip(self, telemetry, turns, start, end)
        seen.append((telemetry.get("middle_window_tokens"), self.threshold_tokens, skipped))
        return skipped

    monkeypatch.setattr(ContextCompressor, "_feasibility_skip", feasibility_skip)
    transcript = _talk(30, 2_200)

    result = engine.compress(list(transcript), current_tokens=210_000)

    (middle, figure, skipped), = seen
    assert 14_000 <= middle <= 16_000, f"the fixture's middle is {middle} tokens, not about 15,000"
    assert skipped is False
    summaries = [prompt for prompt in llm.calls if "one-line summaries" not in prompt]
    assert len(summaries) >= 1, "the net dropped the middle without asking for a summary"
    assert len(result) < len(transcript) and _valid(result)
    assert len(_events(tmp_path)) == 1
    # Why the net reads the reported level and not the warm figure: the built-in skips its summary, after a
    # strike, for a middle under a tenth of ``threshold_tokens``. A tenth of the warm figure is 20,000.
    assert figure == 100_000 and middle >= figure * 0.10
    assert middle < engine._warm_threshold() * 0.10


# ── scope ────────────────────────────────────────────────────────────────────

def test_a_machine_paced_session_writes_no_fallback_event(llm, tmp_path, monkeypatch):
    engine = _engine(platform="cron")
    builtin = _spy_builtin(monkeypatch)
    transcript = _transcript(14)

    result = engine.compress(list(transcript), current_tokens=600_000)

    assert len(result) < len(transcript) and builtin == [len(transcript)]
    assert not (tmp_path / "ctxpkg").exists()
