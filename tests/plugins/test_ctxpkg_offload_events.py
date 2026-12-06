"""``offload`` events (context store, step 17's source): one per entry the engine stores.

An episode a compaction writes and a tool copy the cold prune writes each leave one ``offload`` event with the
entry's id, the session that stored it and its kind. A row that already exists, a reindex and a machine-paced
session leave none.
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
from plugins.context_engine.ctxpkg import CtxpkgEngine
from plugins.context_engine.ctxpkg import index as index_module
from plugins.context_engine.ctxpkg import reindex as reindex_module
from plugins.context_engine.ctxpkg import store as store_module
from plugins.context_engine.ctxpkg.store import EpisodeStore

SESSION = "20260101_000000_aaaaaaaa"
BIG = 8


def _llm(**kwargs):
    prompt = kwargs["messages"][0]["content"]
    if "one-line summaries" in prompt:
        refs = [line[4:].strip() for line in prompt.splitlines() if line.startswith("### ep-")]
        text = "\n".join(f"{ref}: did the step and passed" for ref in refs)
    else:
        text = "## Summary\nThe earlier turns ran the checks and they passed. Next: carry on."
    return SimpleNamespace(choices=[SimpleNamespace(message={"content": text})])


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    for name in ("HERMES_SESSION_SOURCE", "HERMES_SINGLE_QUERY_SESSION", "HERMES_SESSION_SOURCE_EXPLICIT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(store_module, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(config_module, "load_config_readonly", dict)
    monkeypatch.setattr(auxiliary_client, "call_llm", _llm)
    monkeypatch.setattr(compressor_module, "call_llm", _llm)


def _engine(platform="discord", context=200_000, threshold=100_000):
    engine = CtxpkgEngine(model="test-model")
    engine._config_context_length = context
    engine.quiet_mode = True
    engine.protect_first_n = 3
    engine.protect_last_n = 20
    engine._threshold_tokens = threshold
    engine.on_session_start(SESSION, platform=platform)
    return engine


def _turn(index, content, rounds=1):
    rows = [{"role": "user", "content": f"turn {index}: please run step {index}"}]
    for number in range(rounds):
        call_id = f"c{index}-{number}"
        rows.append({"role": "assistant", "content": None, "tool_calls": [{
            "id": call_id, "type": "function",
            "function": {"name": "terminal", "arguments": json.dumps({"command": f"make build-{index}-{number}"})}}]})
        rows.append({"role": "tool", "content": f"{content} {index}-{number}", "tool_call_id": call_id})
    rows.append({"role": "assistant", "content": f"answer {index}: done"})
    return rows


def _prune_transcript():
    """Eight old 10,000-character results, then six short turns of protected tail."""
    rows = [{"role": "system", "content": "You are a test driver."}]
    for index in range(1, BIG + 1):
        rows += _turn(index, f"big{index} FIRST LINE\n" + "\n".join(
            f"big{index} line {number:04d} /srv/big{index}/file_{number}.py ok" for number in range(260)))
    for index in range(100, 106):
        rows += _turn(index, "tail result")
    return rows


def _compaction_transcript(turns=14):
    rows = [{"role": "system", "content": "You are a test driver."}]
    for index in range(1, turns + 1):
        rows += _turn(index, "result " + "y" * 300, rounds=2)
    return rows


def _rows(tmp_path, sql):
    path = tmp_path / "ctxpkg" / "index.db"
    if not path.exists():
        return []
    with closing(sqlite3.connect(str(path))) as connection:
        connection.row_factory = sqlite3.Row
        return [dict(row) for row in connection.execute(sql)]


def _offloads(tmp_path):
    return _rows(tmp_path, "SELECT at, entry_id, session_id, reason, detail FROM events WHERE action='offload' ORDER BY id")


def _entries(tmp_path):
    return _rows(tmp_path, "SELECT id, lineage, ref, kind, chars, created_at FROM entries ORDER BY id")


def test_a_cold_prune_leaves_one_offload_event_per_tool_copy_with_the_session(tmp_path):
    engine = _engine()

    engine.prune_tool_results_only(_prune_transcript(), cold_cache=True)

    entries, events = _entries(tmp_path), _offloads(tmp_path)
    assert len(entries) == BIG and {entry["kind"] for entry in entries} == {"tool"}
    assert [event["entry_id"] for event in events] == [entry["id"] for entry in entries], "one event per entry"
    for entry, event in zip(entries, events):
        assert event["session_id"] == SESSION and event["reason"] is None
        assert event["at"] == entry["created_at"]
        assert json.loads(event["detail"]) == {
            "kind": "tool", "lineage": entry["lineage"], "ref": entry["ref"], "chars": entry["chars"]}


def test_an_episode_compaction_leaves_one_offload_event_per_episode_with_the_session(tmp_path):
    engine = _engine(context=1_000_000, threshold=500_000)
    transcript = _compaction_transcript()

    result = engine.compress(list(transcript), current_tokens=210_000)

    entries, events = _entries(tmp_path), _offloads(tmp_path)
    assert len(result) < len(transcript) and entries, "the compaction wrote no episode"
    assert {entry["kind"] for entry in entries} == {"turn"}
    assert [event["entry_id"] for event in events] == [entry["id"] for entry in entries]
    assert {event["session_id"] for event in events} == {SESSION}
    assert {json.loads(event["detail"])["kind"] for event in events} == {"turn"}


def test_the_event_detail_holds_no_entry_text(tmp_path):
    store = EpisodeStore.for_session(SESSION)
    store.session_id = SESSION

    store.write_episode("user: the SECRETPHRASE of the orchard\nassistant: noted\n", turn_first=1, turn_last=1,
                        summary="talked about SECRETPHRASE")

    (event,) = _offloads(tmp_path)
    assert "SECRETPHRASE" not in event["detail"] and sorted(json.loads(event["detail"])) == [
        "chars", "kind", "lineage", "ref"]


def test_a_store_that_knows_no_session_writes_the_entry_and_no_event(tmp_path):
    EpisodeStore.for_session(SESSION).write_episode("user: hello\nassistant: hi\n", turn_first=1, turn_last=1)

    assert len(_entries(tmp_path)) == 1 and _offloads(tmp_path) == []


def test_a_row_that_exists_gets_no_second_event(tmp_path):
    base = tmp_path / "ctxpkg"
    base.mkdir()
    for text in ("first text", "the text again, changed"):
        index_module.add_entry(base, lineage=SESSION, ref="ep-0001", text=text, offload_event=True,
                               session_id=SESSION)

    assert len(_entries(tmp_path)) == 1 and len(_offloads(tmp_path)) == 1


def test_add_entry_writes_no_event_unless_asked(tmp_path):
    base = tmp_path / "ctxpkg"
    base.mkdir()
    index_module.add_entry(base, lineage=SESSION, ref="ep-0001", text="some text")

    assert len(_entries(tmp_path)) == 1 and _offloads(tmp_path) == []


def test_a_reindex_writes_no_offload_event(tmp_path):
    directory = tmp_path / "ctxpkg" / SESSION
    directory.mkdir(parents=True)
    for number in (1, 2):
        (directory / f"ep-{number:04d}.md").write_text(f"user: an old episode {number}\nassistant: done\n",
                                                       encoding="utf-8")

    answer = reindex_module.reindex(tmp_path / "ctxpkg", apply=True)

    assert answer["changed"] == 2 and len(_entries(tmp_path)) == 2
    assert _offloads(tmp_path) == [], "a reindex stores nothing new"


@pytest.mark.parametrize("platform", ["cron", "subagent"])
def test_a_machine_paced_session_writes_no_offload_event(tmp_path, platform):
    engine = _engine(platform=platform)

    engine.prune_tool_results_only(_prune_transcript(), cold_cache=True)

    assert _offloads(tmp_path) == [] and _entries(tmp_path) == []
