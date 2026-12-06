"""Machine-paced runs stay on the built-in path (context store, step 8).

A delegated child, a cron run, a finite one-shot and every other machine-paced session keep the built-in
compaction at the host's own trigger, and write nothing to the seat's store: no episode, no index row, no
sweep, no warmth, no life extension. An interactive session writes episodes, and holds the host's
micro-compaction off (the engine sets ``_micro_compact_enabled`` False at session start).
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from contextlib import closing
from types import SimpleNamespace

import pytest

import agent.context_compressor as compressor_module
import hermes_cli.config as config_module
from agent import auxiliary_client
from agent.context_compressor import COMPRESSED_SUMMARY_METADATA_KEY, ContextCompressor
from agent.turn_finalizer import _micro_compact_after_turn
from gateway.session_finite import finite_turn_scope
from plugins.context_engine.ctxpkg import CtxpkgEngine
from plugins.context_engine.ctxpkg import store as store_module
from plugins.context_engine.ctxpkg.store import EpisodeStore

SESSION = "20260101_000000_aaaaaaaa"
OTHER = "20251220_000000_bbbbbbbb"
DAY = 86_400.0
LOGGER = logging.getLogger(__name__)
SENTINEL = [{"role": "user", "content": "WHAT THE BUILT-IN RETURNED"}]
MACHINE = ("subagent", "cron", "oneshot", "webhook", "kanban", "api", "api_server", "tool", "batch", "curator",
           "a2a", "msgraph_webhook", "gateway_hygiene")
INTERACTIVE = ("discord", "cli", "telegram", "tui", "desktop")


def _msg(role, text=None, tool_calls=None, tool_call_id=None):
    message = {"role": role}
    if text is not None:
        message["content"] = text
    if tool_calls:
        message["tool_calls"] = tool_calls
    if tool_call_id is not None:
        message["tool_call_id"] = tool_call_id
    return message


def _transcript(turns):
    rows = [_msg("system", "You are a test driver.")]
    for index in range(1, turns + 1):
        rows.append(_msg("user", f"turn {index}: please run the step {index} check"))
        for round_index in range(2):
            call_id = f"c{index}-{round_index}"
            rows.append(_msg("assistant", None, [{"id": call_id, "type": "function", "function": {
                "name": "terminal", "arguments": json.dumps({"command": f"cmd {index} {round_index}"})}}]))
            rows.append(_msg("tool", f"result {index}-{round_index} " + "y" * 300, tool_call_id=call_id))
        rows.append(_msg("assistant", f"answer {index}: done"))
    return rows


def _fake_llm(**kwargs):
    prompt = kwargs["messages"][0]["content"]
    if "one-line summaries" in prompt:
        refs = [line[4:].strip() for line in prompt.splitlines() if line.startswith("### ep-")]
        text = "\n".join(f"{ref}: did the step and passed" for ref in refs)
    else:
        text = "goal: ship step 8. next: run the tests."
    return SimpleNamespace(choices=[SimpleNamespace(message={"content": text})])


@pytest.fixture(autouse=True)
def _pinned_session_env(monkeypatch):
    """The session source comes from the platform alone, whatever shell runs the suite."""
    for name in ("HERMES_SESSION_SOURCE", "HERMES_SINGLE_QUERY_SESSION", "HERMES_SESSION_SOURCE_EXPLICIT"):
        monkeypatch.delenv(name, raising=False)


def _engine(tmp_path, monkeypatch, config=None):
    monkeypatch.setattr(store_module, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(config_module, "load_config_readonly", lambda: config or {})
    monkeypatch.setattr(auxiliary_client, "call_llm", _fake_llm)
    monkeypatch.setattr(compressor_module, "call_llm", _fake_llm)
    engine = CtxpkgEngine(model="test-model")
    engine._config_context_length = 200_000
    engine.quiet_mode = True
    engine.protect_first_n = 3
    engine.protect_last_n = 20
    engine._threshold_tokens = 100_000
    return engine


def _seed(tmp_path, monkeypatch):
    """An expired entry and a live one in another lineage: bait for the sweep and for a recall."""
    monkeypatch.setattr(store_module, "get_hermes_home", lambda: tmp_path)
    other = EpisodeStore.for_session(OTHER, None)
    expired = other.write_episode("an expired body", turn_first=1, turn_last=1, created_at=time.time() - 31 * DAY)
    live = other.write_episode("a live quokka body", turn_first=2, turn_last=2, summary="quokka")
    return other, expired, live


def _snapshot(tmp_path):
    """Every file under the home with its bytes, and every row of the index."""
    files = {str(path.relative_to(tmp_path)): path.read_bytes() for path in sorted(tmp_path.rglob("*"))
             if path.is_file() and not path.name.startswith("index.db")}
    with closing(sqlite3.connect(str(tmp_path / "ctxpkg" / "index.db"))) as connection:
        rows = {table: connection.execute(f"SELECT * FROM {table} ORDER BY 1").fetchall()
                for table in ("entries", "events", "meta")}
    return files, rows


def _builtin(monkeypatch):
    """Stand in for the built-in compaction; returns the list of calls it received."""
    calls = []

    def compress(self, messages, *args, **kwargs):
        calls.append(len(messages))
        return SENTINEL

    monkeypatch.setattr(ContextCompressor, "compress", compress)
    return calls


# ── the scope ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("platform", MACHINE)
def test_a_machine_paced_platform_is_not_interactive(tmp_path, monkeypatch, platform):
    engine = _engine(tmp_path, monkeypatch)

    engine.on_session_start(SESSION, platform=platform)

    assert engine.scope_interactive is False


@pytest.mark.parametrize("platform", INTERACTIVE)
def test_a_human_paced_platform_is_interactive(tmp_path, monkeypatch, platform):
    engine = _engine(tmp_path, monkeypatch)

    engine.on_session_start(SESSION, platform=platform)

    assert engine.scope_interactive is True


def test_a_child_is_judged_by_its_platform_and_a_session_source_overrides_a_human_platform(tmp_path, monkeypatch):
    engine = _engine(tmp_path, monkeypatch)
    # a delegated child's session env still carries its parent's source: the platform itself decides
    monkeypatch.setenv("HERMES_SESSION_SOURCE", "discord")
    engine.on_session_start(SESSION, platform="subagent")
    assert engine.scope_interactive is False
    # a cron run whose platform label is the delivery target
    monkeypatch.setenv("HERMES_SESSION_SOURCE", "cron")
    engine.on_session_start(SESSION, platform="discord")
    assert engine.scope_interactive is False
    monkeypatch.delenv("HERMES_SESSION_SOURCE")
    engine.on_session_start(SESSION, platform="discord")
    assert engine.scope_interactive is True


def test_a_finite_one_shot_is_not_interactive(tmp_path, monkeypatch):
    engine = _engine(tmp_path, monkeypatch)

    with finite_turn_scope(True):
        engine.on_session_start(SESSION, platform="cli")
    assert engine.scope_interactive is False
    with finite_turn_scope(False):
        engine.on_session_start(SESSION, platform="cli")
    assert engine.scope_interactive is True
    # ``hermes chat -q``: a single query on the cli platform
    monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", "1")
    engine.on_session_start(SESSION, platform="cli")
    assert engine.scope_interactive is False


def test_a_session_start_without_a_platform_keeps_the_previous_scope(tmp_path, monkeypatch):
    engine = _engine(tmp_path, monkeypatch)
    assert engine.scope_interactive is None, "before any session start the scope is not known"

    engine.on_session_start(SESSION, platform="cron")
    engine.on_session_start(SESSION)             # the host drops an empty platform
    engine.on_session_start(SESSION, platform="")
    assert engine.scope_interactive is False
    engine.on_session_start(SESSION, platform="discord")
    engine.on_session_start(SESSION, boundary_reason="compression", old_session_id=SESSION)
    assert engine.scope_interactive is True


# ── a machine-paced session takes the built-in paths and writes nothing ──────

@pytest.mark.parametrize("platform", ["subagent", "cron", "finite one-shot"])
def test_a_machine_paced_compress_is_the_built_in_and_the_store_has_no_new_file_or_row(
        tmp_path, monkeypatch, platform):
    _seed(tmp_path, monkeypatch)
    engine = _engine(tmp_path, monkeypatch)
    host_threshold = engine.threshold_tokens
    calls = _builtin(monkeypatch)
    before = _snapshot(tmp_path)

    if platform == "finite one-shot":
        with finite_turn_scope(True):
            engine.on_session_start(SESSION, platform="cli")
    else:
        engine.on_session_start(SESSION, platform=platform)
    transcript = _transcript(10)
    result = engine.compress(transcript, current_tokens=150_000, force=True)
    engine.on_turn_complete(transcript + [_msg("assistant", "see ep-0001 and ep-0002")])

    assert result is SENTINEL and calls == [len(transcript)]
    assert engine.threshold_tokens == host_threshold == 100_000
    assert _snapshot(tmp_path) == before, "a machine-paced session wrote to the store"
    assert not (tmp_path / "ctxpkg" / SESSION).exists()


def test_a_machine_paced_prune_is_the_built_in(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch)
    engine = _engine(tmp_path, monkeypatch, {"ctxpkg": {"view": "structured"}})
    engine.on_session_start(SESSION, platform="cron")
    seen = []

    def prune(self, messages, current_tokens=None, *, cold_cache=False, turn_start=None):
        seen.append((len(messages), cold_cache, turn_start))
        return messages, 7

    monkeypatch.setattr(ContextCompressor, "prune_tool_results_only", prune)
    before = _snapshot(tmp_path)
    transcript = _transcript(4)

    # a structured seat declines the cold offload in an interactive session; a cron run gets the built-in
    assert engine.prune_tool_results_only(transcript, 1000, cold_cache=True, turn_start=3) == (transcript, 7)
    assert seen == [(len(transcript), True, 3)]
    assert _snapshot(tmp_path) == before
    # and the structured view serves nothing and records nothing
    engine.view_allowed = True
    engine.request_uids = [None] * len(transcript)
    assert callable(engine.select_context)
    assert engine.select_context(transcript, conversation_messages=transcript) is None
    assert _snapshot(tmp_path) == before


def test_an_interactive_session_writes_episodes(tmp_path, monkeypatch):
    engine = _engine(tmp_path, monkeypatch)
    calls = _builtin(monkeypatch)

    engine.on_session_start(SESSION, platform="discord")
    result = engine.compress(_transcript(10), current_tokens=150_000, force=True)

    assert calls == [] and result is not SENTINEL
    refs = engine.store.refs()
    assert len(refs) > 1
    with closing(sqlite3.connect(str(tmp_path / "ctxpkg" / "index.db"))) as connection:
        assert connection.execute("SELECT count(*) FROM entries WHERE lineage=?", (SESSION,)).fetchone() == (
            len(refs),)


def test_a_session_that_never_started_behaves_as_before_the_gate(tmp_path, monkeypatch):
    """An engine driven without ``on_session_start`` (an older host, a test) keeps the episode path."""
    engine = _engine(tmp_path, monkeypatch)
    engine._session_id = SESSION
    calls = _builtin(monkeypatch)

    engine.compress(_transcript(10), current_tokens=150_000, force=True)

    assert calls == [] and engine.store.refs()


# ── the sweep and the tools ──────────────────────────────────────────────────

def test_only_an_interactive_session_sweeps_and_not_at_its_start(tmp_path, monkeypatch):
    """No session start sweeps (a fork is not yet known as one there); the cold pass of an interactive
    session does, and a machine-paced session's does not."""
    other, expired, _live = _seed(tmp_path, monkeypatch)
    engine = _engine(tmp_path, monkeypatch)
    before = _snapshot(tmp_path)
    rows = [{"role": "system", "content": "s"}, {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"}]

    for platform in ("cron", "subagent", "webhook"):
        engine.on_session_start(SESSION, platform=platform)
        engine.prune_tool_results_only(list(rows), cold_cache=True)
    assert _snapshot(tmp_path) == before and (other.root / f"{expired}.md").is_file()

    engine.on_session_start(SESSION, platform="discord")
    assert _snapshot(tmp_path) == before, "an interactive session start swept or wrote"
    engine.prune_tool_results_only(list(rows), cold_cache=True)
    assert not (other.root / f"{expired}.md").exists()


def test_a_machine_paced_session_can_search_and_recall_but_writes_nothing(tmp_path, monkeypatch):
    _other, expired, live = _seed(tmp_path, monkeypatch)
    engine = _engine(tmp_path, monkeypatch)
    engine.on_session_start(SESSION, platform="subagent")
    mine = EpisodeStore.for_session(SESSION, None).write_episode("my own body", turn_first=1, turn_last=1)
    before = _snapshot(tmp_path)

    assert [schema["name"] for schema in engine.get_tool_schemas()] == ["context_search", "recall", "context_mark"]
    found = json.loads(engine.handle_tool_call("context_search", {"query": "quokka"}))
    recalled = json.loads(engine.handle_tool_call("recall", {"ref": f"{OTHER}/{live}"}))
    own = json.loads(engine.handle_tool_call("recall", {"ref": mine}))
    gone = json.loads(engine.handle_tool_call("recall", {"ref": f"{OTHER}/{expired}"}))
    marked = json.loads(engine.handle_tool_call("context_mark", {"ref": f"{OTHER}/{live}", "level": "permanent"}))

    assert [row["ref"] for row in found["results"]] == [f"{OTHER}/{live}"]
    assert recalled["text"] == "a live quokka body" and recalled["life"].startswith("expires ")
    assert own["text"] == "my own body"
    assert "expired on" in gone["error"]
    assert set(marked) == {"error"} and "interactive" in marked["error"]
    assert _snapshot(tmp_path) == before, "a machine-paced tool call wrote to the store"

    # the same calls from an interactive session are uses: they extend and mark
    engine.on_session_start(SESSION, platform="discord")
    json.loads(engine.handle_tool_call("recall", {"ref": f"{OTHER}/{live}"}))
    assert json.loads(engine.handle_tool_call(
        "context_mark", {"ref": f"{OTHER}/{live}", "level": "permanent"}))["new"]["life"] == "permanent"
    with closing(sqlite3.connect(str(tmp_path / "ctxpkg" / "index.db"))) as connection:
        assert [row[0] for row in connection.execute(
            "SELECT action FROM events WHERE action != 'expire' ORDER BY id")] == ["recall", "permanent"]


# ── micro-compaction is held off in an interactive session ───────────────────

def _host_agent(engine, platform, turn):
    return SimpleNamespace(
        context_compressor=engine, compression_enabled=True, model="test-model", session_id=SESSION,
        platform=platform, _user_turn_count=turn, max_compression_attempts=3,
        _compression_feasibility_checked=True, _inflight_turn_session_id=SESSION,
        _emit_status=lambda _message: None, _safe_print=lambda *_args: None,
        _compress_context=lambda *_args, **_kwargs: pytest.fail("threshold compression must not run here"),
    )


def _twelve_turns(engine, platform, monkeypatch):
    """Twelve finished turns through the host's post-turn micro-compaction entry; returns (messages, calls)."""
    monkeypatch.setattr("agent.prompt_cache_lifecycle.warmer.keep_warm_enabled", lambda: False)
    summaries = []
    engine._micro_summarize_one = lambda text: summaries.append(text) or "ROLLING SUMMARY"
    messages = [_msg("system", "system prompt")]
    for turn in range(1, 13):
        messages.append(_msg("user", f"question {turn}"))
        messages.append(_msg("assistant", f"answer {turn} " + "z" * 400))
        _micro_compact_after_turn(_host_agent(engine, platform, turn), messages, "done", LOGGER, "task")
    return messages, summaries


def _host_sets_micro_compaction(engine):
    """What ``agent/agent_init.py`` sets on the engine before ``on_session_start``."""
    engine.protect_first_n = 1
    engine.protect_last_n = 2
    engine._micro_compact_enabled = True
    engine._micro_compact_every_n_turns = 5


def test_an_interactive_session_holds_micro_compaction_off(tmp_path, monkeypatch):
    engine = _engine(tmp_path, monkeypatch)
    _host_sets_micro_compaction(engine)

    engine.on_session_start(SESSION, platform="discord")
    messages, summaries = _twelve_turns(engine, "discord", monkeypatch)

    assert engine._micro_compact_enabled is False
    assert summaries == [], "a micro-compaction summary call was made in an interactive session"
    assert len(messages) == 25 and not [m for m in messages if m.get(COMPRESSED_SUMMARY_METADATA_KEY)]
    assert [m["content"] for m in messages[1:3]] == ["question 1", "answer 1 " + "z" * 400]


def test_a_cron_session_keeps_the_hosts_micro_compaction(tmp_path, monkeypatch):
    engine = _engine(tmp_path, monkeypatch)
    _host_sets_micro_compaction(engine)

    engine.on_session_start(SESSION, platform="cron")
    messages, summaries = _twelve_turns(engine, "cron", monkeypatch)

    assert engine._micro_compact_enabled is True
    assert summaries, "the host's micro-compaction no longer runs in a cron session"
    assert [m for m in messages if m.get(COMPRESSED_SUMMARY_METADATA_KEY)]
    assert not (tmp_path / "ctxpkg").exists(), "a cron session's micro-compaction wrote to the store"


def test_a_host_that_left_micro_compaction_off_is_left_alone(tmp_path, monkeypatch):
    engine = _engine(tmp_path, monkeypatch)

    engine.on_session_start(SESSION, platform="cron")
    assert engine._micro_compact_enabled is False
    engine.on_session_start(SESSION, platform="discord")
    assert engine._micro_compact_enabled is False
