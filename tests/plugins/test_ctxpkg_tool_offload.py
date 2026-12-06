"""Tool output into the store on the cold prune (context store, step 12).

On a cold cache the engine runs the inherited prune with a 2,000-character floor and copies every original the
prune shortened into the store as a ``tool`` entry. The stub is the host's own, with its ``cache/pruned``
pointer; the copy is found with ``context_search``. Interactive sessions only.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest

import hermes_cli.config as config_module
from hermes_constants import get_hermes_home
import plugins.context_engine.ctxpkg as ctxpkg_module
from plugins.context_engine.ctxpkg import CtxpkgEngine
from plugins.context_engine.ctxpkg import store as store_module
from plugins.context_engine.ctxpkg import sweep as sweep_module
from plugins.context_engine.ctxpkg.store import EpisodeStore

SESSION = "20260101_000000_aaaaaaaa"
POINTER = " — full result: "
DAY = 86_400.0
BIG = 8


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    for name in ("HERMES_SESSION_SOURCE", "HERMES_SINGLE_QUERY_SESSION", "HERMES_SESSION_SOURCE_EXPLICIT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(store_module, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(config_module, "load_config_readonly", dict)


def _engine(platform="discord", session=SESSION):
    engine = CtxpkgEngine(model="test-model")
    engine._config_context_length = 200_000
    engine.quiet_mode = True
    engine.protect_first_n = 3
    engine.protect_last_n = 20
    engine._threshold_tokens = 100_000
    engine.on_session_start(session, platform=platform)
    return engine


def _body(tag, chars):
    lines = [f"{tag} line {number:04d} of the output /srv/{tag}/file_{number}.py ok" for number in range(500)]
    text = f"{tag} FIRST LINE commit 31eb74209e88\n" + "\n".join(lines)
    return text[:chars - len(f"\n{tag} END")] + f"\n{tag} END"


def _call(call_id, name, arguments):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def _turn(index, call_id, name, arguments, content):
    return [
        {"role": "user", "content": f"turn {index}: please run step {index}"},
        {"role": "assistant", "content": None, "tool_calls": [_call(call_id, name, arguments)]},
        {"role": "tool", "content": content, "tool_call_id": call_id},
        {"role": "assistant", "content": f"answer {index}: done"},
    ]


def _tail(first=100, count=6):
    rows = []
    for index in range(first, first + count):
        rows += _turn(index, f"tail{index}", "terminal", {"command": f"echo {index}"}, f"tail result {index}")
    return rows


def _transcript(extra=()):
    """Eight old 10,000-character results (80,000 characters), *extra* turns, then 24 rows of protected tail."""
    rows = [{"role": "system", "content": "You are a test driver."}]
    for index in range(1, BIG + 1):
        rows += _turn(index, f"big{index}", "terminal", {"command": f"make build-{index} --verbose"},
                      _body(f"big{index}", 10_000))
    for turn in extra:
        rows += turn
    return rows + _tail()


def _entries(tmp_path, where="kind='tool'"):
    path = tmp_path / "ctxpkg" / "index.db"
    if not path.exists():
        return []
    with closing(sqlite3.connect(str(path))) as connection:
        connection.row_factory = sqlite3.Row
        return [dict(row) for row in connection.execute(
            f"SELECT lineage, ref, kind, tool, archive, summary, chars, created_at, expires_at FROM entries"
            f" WHERE {where} ORDER BY id")]


def _text(tmp_path, entry):
    return (tmp_path / "ctxpkg" / entry["lineage"] / f"{entry['ref']}.md").read_text(encoding="utf-8")


def _shortened(messages, pruned):
    return [(index, before, after) for index, (before, after) in enumerate(zip(messages, pruned))
            if before.get("role") == "tool" and before.get("content") != after.get("content")]


def _stub_path(stub):
    return stub.split(POINTER, 1)[1].split()[0]


# ── the copy ─────────────────────────────────────────────────────────────────

def test_a_cold_prune_copies_every_original_it_shortened_and_leaves_the_stub_alone(tmp_path):
    engine = _engine()
    small = _turn(11, "small", "terminal", {"command": "true"}, _body("small", 1_500))
    middle = _turn(12, "middle", "terminal", {"command": "make middle"}, _body("middle", 2_500))
    messages = _transcript([small, middle])
    host = _engine(platform="cron")
    host.proactive_prune_min_result_chars = 2_000                    # the host's prune at the same floor
    native = host.prune_tool_results_only(list(messages), cold_cache=True)[0]
    assert _entries(tmp_path) == []

    pruned, count = engine.prune_tool_results_only(messages, cold_cache=True)

    changed = _shortened(messages, pruned)
    assert pruned is not messages and count == len(changed) == BIG + 1
    entries = _entries(tmp_path)
    assert len(entries) == BIG + 1, "one tool entry per shortened row"
    assert [_text(tmp_path, entry) for entry in entries] == [before["content"] for _, before, _ in changed], (
        "a copy differs from the original")
    for entry, (_, before, after) in zip(entries, changed):
        stub = after["content"]
        assert POINTER in stub and "/cache/pruned/" in stub, "the stub lost the native pointer"
        assert entry["ref"] not in stub and "ep-" not in stub, "the stub names the store's ref"
        assert entry["archive"] == _stub_path(stub)
        assert (entry["kind"], entry["tool"], entry["chars"]) == ("tool", "terminal", len(before["content"]))
        assert entry["expires_at"] == entry["created_at"] + 30 * DAY
    # the 2,000-character floor of the cold pass: 2,500 is shortened, 1,500 is left whole
    by_id = {after["tool_call_id"]: after["content"] for after in pruned if after.get("role") == "tool"}
    assert by_id["small"] == small[2]["content"] and POINTER in by_id["middle"]
    assert getattr(ctxpkg_module, "COLD_PRUNE_MIN_RESULT_CHARS", None) == 2_000 and engine.proactive_prune_min_result_chars == 8_000
    # what the engine returns is what the host's prune returns: same rows, same stubs but for the file names
    assert [row.get("content") if POINTER not in str(row.get("content")) else row["content"].split(POINTER)[0]
            for row in pruned] == [
        row.get("content") if POINTER not in str(row.get("content")) else row["content"].split(POINTER)[0]
        for row in native]
    # the per-lineage index names the kind too, so a reindex can rebuild the row
    rows = [row for row in engine.store.index() if row.get("kind") == "tool"]
    assert len(rows) == BIG + 1 and rows[0]["tool"] == "terminal" and rows[0]["archive"] == entries[0]["archive"]
    assert engine.store.next_turn() == 1, "a tool entry moved the turn numbering"
    # a second cold pass over the pruned list copies nothing again
    again, _ = engine.prune_tool_results_only(pruned, cold_cache=True)
    assert len(_entries(tmp_path)) == BIG + 1 and again is pruned


def test_the_copy_is_found_by_search_and_read_by_recall(tmp_path):
    engine = _engine()
    messages = _transcript()

    engine.prune_tool_results_only(messages, cold_cache=True)

    answer = json.loads(engine.handle_tool_call("context_search", {"query": "big7 FIRST LINE", "limit": 3}))
    top = answer["results"][0]
    assert top["kind"] == "tool" and top["tool"] == "terminal"
    assert "make build-7 --verbose" in top["summary"] and "big7 FIRST LINE" in top["summary"]
    assert len(top["summary"]) <= 300
    recalled = json.loads(engine.handle_tool_call("recall", {"ref": top["ref"]}))
    assert recalled["text"] == messages[4 * 6 + 3]["content"]
    assert recalled["text"].startswith("big7 FIRST LINE")


def test_a_read_file_result_names_its_source_file_as_the_archive(tmp_path):
    source = get_hermes_home() / "cache" / "pruned"
    source.mkdir(parents=True, exist_ok=True)
    (source / "session_20260101T000000Z_terminal_abcd1234.txt").write_text("the archived original\n")
    path = str(source / "session_20260101T000000Z_terminal_abcd1234.txt")
    engine = _engine()
    reading = _turn(11, "readback", "read_file", {"path": path}, _body("readback", 6_000))
    messages = _transcript([reading])
    before_files = sorted(item.name for item in source.iterdir())

    pruned, _ = engine.prune_tool_results_only(messages, cold_cache=True)

    (entry,) = _entries(tmp_path, "tool='read_file'")
    stub = next(row["content"] for row in pruned if row.get("tool_call_id") == "readback")
    assert _stub_path(stub).endswith("cache/pruned/session_20260101T000000Z_terminal_abcd1234.txt")
    assert entry["archive"] == _stub_path(stub)
    assert _text(tmp_path, entry) == reading[2]["content"]
    new_files = [name for name in sorted(item.name for item in source.iterdir()) if name not in before_files]
    assert not [name for name in new_files if "readback" in name or "read_file" in name], (
        "the host wrote an archive for a read-back")


def test_a_duplicate_back_reference_and_an_image_row_create_no_entry(tmp_path):
    engine = _engine()
    same = _body("twin", 5_000)
    older = _turn(11, "twin-old", "terminal", {"command": "make twin"}, same)
    newer = _turn(12, "twin-new", "terminal", {"command": "make twin"}, same)
    image = _turn(13, "shot", "browser_screenshot", {"url": "http://example.test"}, [
        {"type": "text", "text": "a screenshot " + "s" * 3_000},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 4_000}}])
    messages = _transcript([older, newer, image])

    pruned, _ = engine.prune_tool_results_only(messages, cold_cache=True)

    by_id = {row["tool_call_id"]: row["content"] for row in pruned if row.get("role") == "tool"}
    assert str(by_id["twin-old"]).startswith("[Duplicate tool output"), "the fixture made no back-reference"
    assert by_id["shot"] != image[2]["content"], "the fixture's image row was not changed by the prune"
    entries = _entries(tmp_path)
    assert sum(_text(tmp_path, entry) == same for entry in entries) == 1, "the duplicate was stored twice"
    assert not [entry for entry in entries if entry["tool"] == "browser_screenshot"]
    assert len(entries) == BIG + 1


# ── redaction, expiry ────────────────────────────────────────────────────────

def test_the_copy_passes_the_hosts_redaction(tmp_path):
    token = "ghp_" + "a1B2c3D4e5" * 4                       # built here: no literal token in this file
    password = "hunter2" + "secretpass"
    body = (_body("leak", 6_000) + f"\nexport MY_SERVICE_TOKEN={'abc123random' + 'stringvalue99'}\ntoken {token}\n"
            f"remote https://deploy:{password}@example.com/repo.git\nleak AFTER")
    leaking = _turn(11, "leak", "terminal", {"command": f"curl -H 'Authorization: Bearer {token}' x"}, body)
    engine = _engine()

    engine.prune_tool_results_only(_transcript([leaking]), cold_cache=True)

    (entry,) = [entry for entry in _entries(tmp_path) if "leak FIRST LINE" in entry["summary"]]
    stored = _text(tmp_path, entry)
    for secret in (token, "abc123randomstringvalue99", password):
        assert secret not in stored and secret not in entry["summary"], "a secret was stored whole"
        assert secret not in json.dumps(engine.store.index())
    assert stored.startswith(_body("leak", 6_000)) and stored.endswith("leak AFTER")
    with closing(sqlite3.connect(str(tmp_path / "ctxpkg" / "index.db"))) as connection:
        assert connection.execute("SELECT count(*) FROM entries_fts WHERE entries_fts MATCH ?",
                                  ('"abc123randomstringvalue99"',)).fetchone()[0] == 0
    # text with no secret is byte for byte (the first test); the other ten here are too
    assert sum(_text(tmp_path, item).startswith("big") for item in _entries(tmp_path)) == BIG


def test_a_copy_expires_and_is_swept_like_any_entry(tmp_path):
    engine = _engine()
    engine.prune_tool_results_only(_transcript(), cold_cache=True)
    entries = _entries(tmp_path)
    assert len(entries) == BIG
    files = [tmp_path / "ctxpkg" / entry["lineage"] / f"{entry['ref']}.md" for entry in entries]
    assert all(path.exists() for path in files)

    early = sweep_module.sweep(tmp_path / "ctxpkg", now=entries[0]["created_at"] + 29 * DAY)
    assert early["removed"] == 0 and all(path.exists() for path in files)
    late = sweep_module.sweep(tmp_path / "ctxpkg", now=entries[0]["created_at"] + 31 * DAY)

    assert late["removed"] == BIG and not [path for path in files if path.exists()]
    assert _entries(tmp_path) == []
    gone = json.loads(engine.handle_tool_call("recall", {"ref": f"{entries[0]['lineage']}/{entries[0]['ref']}"}))
    assert "expired" in gone["error"]


# ── when nothing is copied ───────────────────────────────────────────────────

def test_a_warm_prune_copies_nothing(tmp_path):
    engine = _engine()
    messages = _transcript()

    under, count = engine.prune_tool_results_only(messages, 10_000, cold_cache=False)
    assert under is messages and count == 0, "under the warm trigger nothing is pruned"
    engine.proactive_prune_tokens = 5_000
    engine.proactive_prune_min_reclaim_tokens = 1_000
    over, count = engine.prune_tool_results_only(messages, 150_000, cold_cache=False)

    assert over is not messages and count == BIG, "the fixture's warm prune did not run"
    assert _entries(tmp_path) == [] and not list((tmp_path / "ctxpkg").rglob("ep-*.md"))


@pytest.mark.parametrize("kind", ["cron", "bg", "fork"])
def test_a_machine_paced_session_copies_nothing(tmp_path, kind):
    if kind == "cron":
        engine = _engine(platform="cron")
    elif kind == "bg":
        engine = _engine(session="bg_101500_a1b2c3")
    else:
        from agent.background_review import _detach_fork_compression

        engine = _engine()
        _detach_fork_compression(SimpleNamespace(context_compressor=engine))
    assert engine.scope_interactive is False
    messages = _transcript([_turn(11, "middle", "terminal", {"command": "make middle"}, _body("middle", 2_500))])

    pruned, count = engine.prune_tool_results_only(messages, cold_cache=True)

    assert pruned is not messages and count == BIG, "the built-in prune did not run"
    middle = next(row["content"] for row in pruned if row.get("tool_call_id") == "middle")
    assert POINTER not in middle, "a machine-paced session got the 2,000-character floor"
    assert _entries(tmp_path) == [] and not list((tmp_path / "ctxpkg").rglob("ep-*.md"))


def test_a_prune_that_commits_nothing_copies_nothing(tmp_path):
    engine = _engine()
    messages = [{"role": "system", "content": "You are a test driver."}]
    messages += _turn(1, "one", "terminal", {"command": "make one"}, _body("one", 9_000)) + _tail()

    pruned, count = engine.prune_tool_results_only(messages, cold_cache=True)

    assert pruned is messages and count == 0, "the reclaim gate let 9,000 characters through"
    assert _entries(tmp_path) == []
    assert engine.proactive_prune_min_result_chars == 8_000


def test_a_failing_store_never_costs_the_prune(tmp_path, monkeypatch, caplog):
    engine = _engine()
    messages = _transcript()

    def refuse(self, *args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(EpisodeStore, "write_episode", refuse)

    with caplog.at_level("DEBUG"):
        pruned, count = engine.prune_tool_results_only(messages, cold_cache=True)

    assert pruned is not messages and count == BIG
    assert all(POINTER in after["content"] for _, _, after in _shortened(messages, pruned))
    assert _entries(tmp_path) == []
    assert engine.proactive_prune_min_result_chars == 8_000


def test_a_structured_seat_still_declines_the_cold_prune(tmp_path, monkeypatch):
    monkeypatch.setattr(config_module, "load_config_readonly", lambda: {"ctxpkg": {"view": "structured"}})
    engine = _engine()
    if not engine._view_is_structured():
        pytest.skip("the structured view is not allowed for this engine in the test environment")
    messages = _transcript()

    pruned, count = engine.prune_tool_results_only(messages, cold_cache=True)

    assert pruned is messages and count == 0 and _entries(tmp_path) == []
