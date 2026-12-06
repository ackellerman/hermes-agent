"""Fixes from the review of steps 12 and 13 (the cold-prune copy, the reindex).

F1  The reindex redacts what it indexes and embeds (five kinds of secret); the files stay as they are.
F2  A symlinked lineage directory is refused before anything in it is opened.
F3  An episode-named file over 20 MB is refused without being read.
Gaps: ``next_turn`` passes over a tool row; a failing copy never costs the prune; a row that is already a
stub is not copied; the command is registered once.
Duplicates: a result this lineage already holds (same content hash, or the same archive) is not copied again.
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from contextlib import closing

import pytest

import hermes_cli.config as config_module
import plugins.context_engine.ctxpkg as ctxpkg_module
from plugins.context_engine.ctxpkg import CtxpkgEngine
from plugins.context_engine.ctxpkg import embed as embed_module
from plugins.context_engine.ctxpkg import index as index_module
from plugins.context_engine.ctxpkg import offload as offload_module
from plugins.context_engine.ctxpkg import reindex as reindex_module
from plugins.context_engine.ctxpkg import store as store_module
from plugins.context_engine.ctxpkg.store import EpisodeStore

SESSION = "20260101_000000_aaaaaaaa"
LINEAGE = "20261101_000000_cccccccc"
POINTER = " — full result: "
# Five kinds of secret, built here so that no literal credential sits in this file.
TOKEN = "ghp_" + "a1B2c3D4e5" * 4
ASSIGNED = "abc123random" + "stringvalue99"
PASSWORD = "hunter2" + "secretpass"
JWT = "eyJhbGciOiJIUzI1NiJ9." + "eyJzdWIiOiIxMjM0NTY3ODkwIn0" + "." + "dBjftJeZ4CVPmB92K27uhbUJU1p1r_wW1gFWFOEjXk"
KEY_LINE = "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC7VJTUt9Us8cKj"
SECRET_TEXT = (f"token {TOKEN}\nexport MY_SERVICE_TOKEN={ASSIGNED}\nremote https://deploy:{PASSWORD}@example.com/r.git\n"
               f"Authorization: Bearer {JWT}\n-----BEGIN PRIVATE KEY-----\n{KEY_LINE}\n{KEY_LINE[::-1]}\n"
               "-----END PRIVATE KEY-----\n")
NEEDLES = (TOKEN, ASSIGNED, PASSWORD, JWT, KEY_LINE)


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    for name in ("HERMES_SESSION_SOURCE", "HERMES_SINGLE_QUERY_SESSION", "HERMES_SESSION_SOURCE_EXPLICIT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(store_module, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(config_module, "load_config_readonly", dict)


def _base(tmp_path):
    return tmp_path / "ctxpkg"


def _old_episode(tmp_path, number, text, summary="", ids=(), lineage=LINEAGE):
    directory = _base(tmp_path) / lineage
    directory.mkdir(parents=True, exist_ok=True)
    ref = f"ep-{number:04d}"
    (directory / f"{ref}.md").write_text(text, encoding="utf-8")
    with open(directory / "index.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"chars": len(text), "created_at": 1_790_000_000.0 + number, "ids": list(ids),
                                 "ref": ref, "summary": summary, "turn_first": number, "turn_last": number}) + "\n")
    return directory / f"{ref}.md"


def _fts_hits(tmp_path, needle):
    with closing(sqlite3.connect(str(_base(tmp_path) / "index.db"))) as connection:
        terms = " ".join(f'"{term}"' for term in index_module._TERM_RE.findall(needle))
        return connection.execute("SELECT count(*) FROM entries_fts WHERE entries_fts MATCH ?", (terms,)).fetchone()[0]


# ── F1: the reindex redacts what it indexes and embeds ───────────────────────

def test_five_kinds_of_secret_in_an_old_file_reach_neither_the_index_nor_the_embedding_request(tmp_path, monkeypatch):
    sent: list[str] = []
    monkeypatch.setattr(embed_module, "_request", lambda settings, text, timeout: sent.append(text) or [1.0, 0.0])
    body = "user: rotate the deploy credentials\n" + SECRET_TEXT + "assistant: rotated\n"
    path = _old_episode(tmp_path, 1, body, summary=f"rotated {TOKEN}", ids=[JWT, "/srv/deploy.sh"])
    blank = _old_episode(tmp_path, 2, f"user: use {TOKEN} for the upload\nassistant: uploaded\n")
    settings = embed_module.EmbedSettings(url="http://127.0.0.1:9", model="fake-embed")

    answer = reindex_module.reindex(_base(tmp_path), apply=True, embed_settings=settings)

    assert (answer["added"], answer["failed"]) == (2, [])
    for needle in NEEDLES:
        assert _fts_hits(tmp_path, needle) == 0, f"the full-text index finds {needle[:12]}..."
        assert not [text for text in sent if needle in text], f"an embedding request holds {needle[:12]}..."
    raw = b"".join(item.read_bytes() for item in _base(tmp_path).glob("index.db*"))
    assert not [needle for needle in NEEDLES if needle.encode() in raw]
    with closing(sqlite3.connect(str(_base(tmp_path) / "index.db"))) as connection:
        rows = connection.execute("SELECT summary, ids FROM entries ORDER BY id").fetchall()
    assert rows[0][0].startswith("rotated ") and json.loads(rows[0][1]) == ["/srv/deploy.sh"]
    assert rows[1][0].startswith("use ") and "for the upload" in rows[1][0]
    assert len(sent) == 2
    assert [row["ref"] for row in index_module.match(_base(tmp_path), "rotate deploy credentials")] == ["ep-0001"]
    # the files are left as they were: a recall of a migrated entry returns the file
    assert path.read_text(encoding="utf-8") == body and TOKEN in blank.read_text(encoding="utf-8")


def test_embed_missing_redacts_a_row_and_a_file_an_older_version_wrote(tmp_path, monkeypatch):
    sent: list[str] = []
    monkeypatch.setattr(embed_module, "_request", lambda settings, text, timeout: sent.append(text) or [1.0, 0.0])
    path = _old_episode(tmp_path, 1, "user: push\n" + SECRET_TEXT)
    index_module.add_entry(_base(tmp_path), lineage=LINEAGE, ref="ep-0001", text="clean", summary=f"pushed {TOKEN}",
                           ids=[JWT])

    embed_module.embed_missing(_base(tmp_path), embed_module.EmbedSettings(url="http://127.0.0.1:9", model="m"))

    assert len(sent) == 1 and "user: push" in sent[0] and "pushed " in sent[0]
    assert not [needle for needle in NEEDLES if needle in sent[0]]
    assert TOKEN in path.read_text(encoding="utf-8")


# ── F2: a symlinked lineage directory ────────────────────────────────────────

def test_a_symlinked_lineage_directory_is_refused_before_anything_in_it_is_opened(tmp_path):
    _old_episode(tmp_path, 1, "user: inside the store\nassistant: ok\n")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "ep-0001.md").write_text("user: OUTSIDE MARKER\n")
    (outside / "index.jsonl").write_text(json.dumps({"ref": "ep-0001", "summary": "outside", "ids": [],
                                                     "created_at": 1.0, "chars": 3}) + "\n")
    (outside / "recalls.jsonl").write_text(json.dumps({"ref": "ep-0001", "status": "ok", "at": 2.0}) + "\n")
    (outside / "view.json").write_text(json.dumps({"stub_calls": {"ep-0001": ["terminal", "{}"]}}))
    os.symlink(outside, _base(tmp_path) / "20261102_000000_dddddddd")
    opened: list[str] = []
    recording = [True]                                         # an audit hook cannot be removed: it is switched off

    def hook(event, args):
        if recording[0] and event in ("open", "os.listdir", "os.scandir") and args \
                and isinstance(args[0], (str, bytes, os.PathLike)):
            opened.append(os.fsdecode(args[0]))

    sys.addaudithook(hook)
    try:
        answer = reindex_module.reindex(_base(tmp_path), apply=True)
    finally:
        recording[0] = False

    under = [path for path in opened if os.path.realpath(path).startswith(str(outside.resolve()))]
    assert under == [], f"the reindex opened files behind the symlink: {under}"
    assert answer["failed"] == [("20261102_000000_dddddddd", "refused path")]
    assert (answer["added"], answer["entries"]) == (1, 1)
    assert index_module.match(_base(tmp_path), "OUTSIDE MARKER") == []
    assert "20261102_000000_dddddddd (refused path)" in reindex_module.render(answer)


# ── F3: a size cap ───────────────────────────────────────────────────────────

def test_an_episode_file_over_20_mb_is_refused_without_being_read(tmp_path, caplog):
    assert index_module.MAX_EPISODE_BYTES == 20 * 1024 * 1024
    _old_episode(tmp_path, 1, "user: a small one\nassistant: ok\n")
    big = _base(tmp_path) / LINEAGE / "ep-0002.md"
    with open(big, "wb") as handle:                            # sparse: 20 MB and one byte, no disk used
        handle.truncate(index_module.MAX_EPISODE_BYTES + 1)
    opened: list[str] = []
    recording = [True]

    def hook(event, args):
        if recording[0] and event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            opened.append(os.fsdecode(args[0]))

    sys.addaudithook(hook)
    try:
        with caplog.at_level("WARNING"):
            dry = reindex_module.reindex(_base(tmp_path))
            answer = reindex_module.reindex(_base(tmp_path), apply=True)
    finally:
        recording[0] = False

    assert not [path for path in opened if path.endswith("ep-0002.md")], "the large file was opened"
    assert dry["failed"] == answer["failed"] == [(f"{LINEAGE}/ep-0002", "too large (20,971,521 bytes)")]
    assert (answer["added"], answer["entries"]) == (1, 1)
    assert "too large" in reindex_module.render(answer)
    assert [record for record in caplog.records if "over the" in record.getMessage()]
    # at exactly the cap a file is read
    with open(big, "wb") as handle:
        handle.truncate(index_module.MAX_EPISODE_BYTES)
    assert reindex_module.reindex(_base(tmp_path))["failed"] == []


def test_the_embedding_pass_does_not_read_a_file_over_the_cap(tmp_path, monkeypatch):
    sent: list[str] = []
    monkeypatch.setattr(embed_module, "_request", lambda settings, text, timeout: sent.append(text) or [1.0, 0.0])
    path = _old_episode(tmp_path, 1, "user: small\n")
    index_module.add_entry(_base(tmp_path), lineage=LINEAGE, ref="ep-0001", text="small", summary="the summary")
    with open(path, "wb") as handle:
        handle.truncate(index_module.MAX_EPISODE_BYTES + 1)

    embed_module.embed_missing(_base(tmp_path), embed_module.EmbedSettings(url="http://127.0.0.1:9", model="m"))

    assert sent == ["the summary"]


# ── the cold-prune copy: gaps and duplicates ─────────────────────────────────

def _engine():
    engine = CtxpkgEngine(model="test-model")
    engine._config_context_length = 200_000
    engine.quiet_mode = True
    engine.protect_first_n = 3
    engine.protect_last_n = 20
    engine._threshold_tokens = 100_000
    engine.on_session_start(SESSION, platform="discord")
    return engine


def _body(tag, chars=10_000):
    lines = [f"{tag} line {number:04d} of the output /srv/{tag}/file_{number}.py ok" for number in range(500)]
    return (f"{tag} FIRST LINE\n" + "\n".join(lines))[:chars]


def _turn(index, call_id, name, arguments, content):
    return [
        {"role": "user", "content": f"turn {index}: please run step {index}"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": call_id, "type": "function", "function": {
            "name": name, "arguments": json.dumps(arguments)}}]},
        {"role": "tool", "content": content, "tool_call_id": call_id},
        {"role": "assistant", "content": f"answer {index}: done"},
    ]


def _transcript(extra=()):
    rows = [{"role": "system", "content": "You are a test driver."}]
    for index in range(1, 9):
        rows += _turn(index, f"big{index}", "terminal", {"command": f"make build-{index}"}, _body(f"big{index}"))
    for turn in extra:
        rows += turn
    for index in range(100, 106):
        rows += _turn(index, f"tail{index}", "terminal", {"command": f"echo {index}"}, f"tail result {index}")
    return rows


def _tool_rows(store):
    return [row for row in store.index() if row.get("kind") == "tool"]


def test_next_turn_passes_over_a_tool_row_written_after_a_turn():
    store = EpisodeStore.for_session(SESSION, None)
    store.write_episode("user: five\n", turn_first=5, turn_last=5)
    assert store.next_turn() == 6

    store.write_episode("a tool output", turn_first=0, turn_last=0, kind="tool", tool="terminal", archive="x")

    assert store.next_turn() == 6, "a tool copy restarted the turn numbering"


def test_a_copy_that_raises_outright_never_costs_the_prune(tmp_path, monkeypatch):
    engine = _engine()
    messages = _transcript()
    host = _engine()
    monkeypatch.setattr(ctxpkg_module, "copy_pruned_originals", lambda *args: (_ for _ in ()).throw(
        RuntimeError("the copy is broken")))

    pruned, count = engine.prune_tool_results_only(messages, cold_cache=True)

    assert pruned is not messages and count == 8
    assert all(POINTER in row["content"] for row in pruned if str(row.get("tool_call_id")).startswith("big"))
    assert _tool_rows(engine.store) == [] and host is not None


def test_a_row_that_is_already_a_stub_is_not_copied():
    store = EpisodeStore.for_session(SESSION, None)
    stub = "[terminal] ran `make` -> exit 0, 9 lines output — full result: ~/.hermes/cache/pruned/s_terminal_1.txt"
    messages = _turn(1, "a", "terminal", {"command": "make"}, stub)
    pruned = [dict(row) for row in messages]
    pruned[2] = {**pruned[2], "content": stub.replace("_1.txt", "_2.txt")}     # the host re-pointed the stub

    assert offload_module.copy_pruned_originals(store, messages, pruned) == 0
    assert _tool_rows(store) == [] and store.refs() == []


def test_the_two_host_names_the_copy_reads_exist():
    """If the host renames either, the copy stops silently (the import fails inside a guarded call)."""
    from tools.tool_result_storage import ARCHIVE_POINTER_SEP, has_archive_pointer

    assert ARCHIVE_POINTER_SEP == POINTER and callable(has_archive_pointer)


def test_a_second_prune_of_the_same_input_adds_no_second_entry(tmp_path):
    engine = _engine()
    messages = _transcript()

    engine.prune_tool_results_only(list(messages), cold_cache=True)
    first = _tool_rows(engine.store)
    engine.prune_tool_results_only(list(messages), cold_cache=True)     # the caller dropped the first result

    rows = _tool_rows(engine.store)
    assert len(first) == 8 and rows == first, f"{len(rows) - len(first)} entries were stored twice"
    assert all(len(row["sha"]) == 64 for row in rows) and len({row["sha"] for row in rows}) == 8
    answer = json.loads(engine.handle_tool_call("context_search", {"query": "big3 FIRST LINE", "limit": 10}))
    assert len([row for row in answer["results"] if row["kind"] == "tool"]) == 1, "search returns the copy twice"
    # another lineage of the seat keeps its own copy
    other = _engine()
    other.on_session_start("20260102_000000_bbbbbbbb", platform="discord")
    other.prune_tool_results_only(list(messages), cold_cache=True)
    assert len(_tool_rows(other.store)) == 8


def test_a_read_back_of_an_archive_the_store_already_holds_adds_no_second_entry(tmp_path):
    from hermes_constants import get_hermes_home

    engine = _engine()
    pruned, _ = engine.prune_tool_results_only(_transcript(), cold_cache=True)
    first = _tool_rows(engine.store)
    stub = next(row["content"] for row in pruned if row.get("tool_call_id") == "big3")
    name = stub.split(POINTER, 1)[1].split()[0].rsplit("/", 1)[1]
    archive = get_hermes_home() / "cache" / "pruned" / name
    assert archive.is_file(), "the fixture's archive is not where the host's read-back looks"
    rendering = "\n".join(f"{number:6d}|{line}" for number, line in enumerate(_body("big3").splitlines(), 1))
    read_back = _turn(50, "readback", "read_file", {"path": str(archive)}, rendering)
    later = list(pruned) + read_back
    for index in range(201, 209):                              # enough new output for the host's reclaim gate
        later += _turn(index, f"new{index}", "terminal", {"command": f"make new-{index}"}, _body(f"new{index}"))
    for index in range(300, 306):                              # and a fresh protected tail
        later += _turn(index, f"tail{index}", "terminal", {"command": f"echo {index}"}, f"tail result {index}")

    again, _ = engine.prune_tool_results_only(later, cold_cache=True)

    stub_again = next(row["content"] for row in again if row.get("tool_call_id") == "readback")
    assert POINTER in stub_again and stub_again.split(POINTER, 1)[1].split()[0].endswith(name), (
        "the fixture's read-back was not shortened to the archive's own pointer")
    rows = _tool_rows(engine.store)
    assert not [row for row in rows if row["tool"] == "read_file"], "the read-back was stored as a second entry"
    assert rows[:len(first)] == first and len(rows) == len(first) + 8


# ── the command is registered once ───────────────────────────────────────────

def test_a_second_load_of_the_engine_does_not_register_the_command_again(monkeypatch):
    from hermes_cli import plugins as plugins_module

    class Collector:
        def __init__(self):
            self.commands = []

        def register_context_engine(self, engine):
            self.engine = engine

        def register_command(self, name, handler, description="", args_hint=""):
            self.commands.append(name)

    manager = plugins_module.get_plugin_manager()
    monkeypatch.setitem(manager._plugin_commands, reindex_module.COMMAND, {"handler": reindex_module.handle})
    held = Collector()
    ctxpkg_module.register(held)
    assert held.commands == [], "the command was registered again over its own handler"

    monkeypatch.setitem(manager._plugin_commands, reindex_module.COMMAND, {"handler": print})
    other = Collector()
    ctxpkg_module.register(other)
    assert other.commands == ["context-store"]
