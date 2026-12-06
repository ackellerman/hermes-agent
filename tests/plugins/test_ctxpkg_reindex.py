"""``/context-store reindex`` (context store, step 13): index rows for the episode files a seat already has."""

from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import closing

import pytest

import hermes_cli.config as config_module
from plugins.context_engine.ctxpkg import index as index_module
from plugins.context_engine.ctxpkg import life as life_module
from plugins.context_engine.ctxpkg import store as store_module

A, B, C = "20261101_000000_aaaaaaaa", "20261102_000000_bbbbbbbb", "20261103_000000_cccccccc"
DAY = 86_400.0
OLD = 1_790_000_000.0          # the creation time the old rows carry
NOW = 1_800_000_000.0          # the migration


def _reindex():
    from plugins.context_engine.ctxpkg import reindex

    return reindex


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setattr(store_module, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(config_module, "load_config_readonly", dict)


def _base(tmp_path):
    return tmp_path / "ctxpkg"


def _episode(tmp_path, lineage, number, text, *, summary="", row=True, ids=(), extra=None):
    directory = _base(tmp_path) / lineage
    directory.mkdir(parents=True, exist_ok=True)
    ref = f"ep-{number:04d}"
    (directory / f"{ref}.md").write_text(text, encoding="utf-8")
    if row:
        line = {"chars": len(text), "created_at": OLD + number, "ids": list(ids), "ref": ref, "summary": summary,
                "turn_first": number, "turn_last": number, **(extra or {})}
        with open(directory / "index.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(line) + "\n")
    return ref


def _fixture(tmp_path):
    """Three lineage directories as an old store leaves them: 7 episode files, no index.db."""
    _episode(tmp_path, A, 1, "user: please fix the kitten feeder\nassistant: done\n", summary="fixed the kitten feeder")
    _episode(tmp_path, A, 2, "user: check the tractor\nwith care\nassistant: \n[tool_call terminal({\"command\": \"ls\"})]\n"
                             "tool: a.txt\nassistant: \n[tool_call read_file({\"path\": \"a.txt\"})]\ntool: body\n",
             ids=["/srv/tractor.py"])                                             # empty summary
    _episode(tmp_path, A, 3, "tool: the stubbed output of a long build\n", summary="build output")
    (_base(tmp_path) / A / "view.json").write_text(json.dumps(
        {"stub_calls": {"ep-0003": ["terminal", "{\"command\": \"make\"}"]}, "blocks": []}))
    _episode(tmp_path, B, 1, "user: the budget review\nassistant: reviewed\n", summary="reviewed the budget")
    _episode(tmp_path, B, 2, "assistant: a marker-only pass\n")                   # empty summary, no user line
    (_base(tmp_path) / B / "recalls.jsonl").write_text(
        json.dumps({"at": OLD + 500, "kind": "done", "ref": "ep-0001", "status": "ok"}) + "\n"
        + json.dumps({"at": OLD + 600, "kind": "done", "ref": "ep-0002", "status": "error"}) + "\n")
    _episode(tmp_path, C, 1, "user: plant the orchard\nassistant: planted\n", summary="planted the orchard")
    _episode(tmp_path, C, 2, "user: an episode a locked index left without any row /srv/orchard/plan.md\n"
                             "assistant: noted\n", row=False)
    # an index row whose file is gone, and a directory with no episodes at all
    with open(_base(tmp_path) / C / "index.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"chars": 5, "created_at": OLD, "ids": [], "ref": "ep-0009", "summary": "gone",
                                 "turn_first": 9, "turn_last": 9}) + "\n")
    (_base(tmp_path) / "20261104_000000_dddddddd").mkdir()
    (_base(tmp_path) / "20261104_000000_dddddddd" / "warm.json").write_text("{}")


def _rows(tmp_path):
    with closing(sqlite3.connect(str(_base(tmp_path) / "index.db"))) as connection:
        connection.row_factory = sqlite3.Row
        return [dict(row) for row in connection.execute("SELECT * FROM entries ORDER BY lineage, ref")]


def _tree(tmp_path):
    """Every file of the store but the index database: name, size, modification time, content."""
    out = {}
    for path in sorted(_base(tmp_path).rglob("*")):
        if path.is_file() and not path.name.startswith("index.db"):
            out[str(path.relative_to(tmp_path))] = (path.stat().st_size, path.stat().st_mtime_ns, path.read_bytes())
    return out


# ── the fixture of three lineage directories ─────────────────────────────────

def test_a_dry_run_counts_and_writes_nothing(tmp_path):
    _fixture(tmp_path)
    before = _tree(tmp_path)

    answer = _reindex().reindex(_base(tmp_path), now=NOW)
    text = _reindex().render(answer)

    assert text.splitlines()[0] == "ctxpkg reindex (dry run, nothing written): 7 entries"
    assert (answer["entries"], answer["added"], answer["indexed"], answer["changed"]) == (7, 7, 0, 0)
    assert answer["kinds"] == {"turn": 6, "tool": 1} and answer["filled"] == 3
    assert answer["missing"] == [f"{C}/ep-0009"] and answer["failed"] == []
    assert "--apply" in text
    assert not (_base(tmp_path) / "index.db").exists(), "a dry run created the index"
    assert _tree(tmp_path) == before


def test_apply_gives_every_episode_file_one_row(tmp_path):
    _fixture(tmp_path)
    before = _tree(tmp_path)

    answer = _reindex().reindex(_base(tmp_path), apply=True, now=NOW)

    rows = _rows(tmp_path)
    files = sorted(f"{path.parent.name}/{path.stem}" for path in _base(tmp_path).glob("*/ep-*.md"))
    assert [f"{row['lineage']}/{row['ref']}" for row in rows] == files and len(rows) == 7
    assert (answer["entries"], answer["added"], answer["changed"]) == (7, 7, 7)
    assert _tree(tmp_path) == before, "the reindex changed or removed a file of the store"
    by = {f"{row['lineage']}/{row['ref']}": row for row in rows}
    # the clock starts at the migration; the creation time is the episode's own
    assert {row["expires_at"] for row in rows} == {NOW + 30 * DAY}
    assert by[f"{A}/ep-0001"]["created_at"] == OLD + 1
    assert by[f"{C}/ep-0002"]["created_at"] == pytest.approx((_base(tmp_path) / C / "ep-0002.md").stat().st_mtime)
    # kinds: a ref in view.json stub_calls is a tool entry
    assert by[f"{A}/ep-0003"]["kind"] == "tool" and by[f"{A}/ep-0003"]["tool"] == "terminal"
    assert sorted(row["kind"] for row in rows).count("turn") == 6
    # no row has an empty summary; a summary that existed is kept
    assert not [row for row in rows if not row["summary"].strip()]
    assert by[f"{A}/ep-0001"]["summary"] == "fixed the kitten feeder"
    assert by[f"{A}/ep-0002"]["summary"] == "check the tractor with care (tools: terminal, read_file)"
    assert by[f"{B}/ep-0002"]["summary"] == "a marker-only pass"
    # ids: the row's own; for a file with no row, the text's
    assert json.loads(by[f"{A}/ep-0002"]["ids"]) == ["/srv/tractor.py"]
    assert "/srv/orchard/plan.md" in json.loads(by[f"{C}/ep-0002"]["ids"])
    # the logged recall
    assert (by[f"{B}/ep-0001"]["recalls"], by[f"{B}/ep-0001"]["last_recall_at"]) == (1, OLD + 500)
    assert sum(row["recalls"] for row in rows) == 1
    # a row whose file is missing is skipped and counted
    assert answer["missing"] == [f"{C}/ep-0009"] and f"{C}/ep-0009" not in by
    # no model is set: no vector, and the reply says so
    assert not [row for row in rows if row["vector"] is not None or row["embed_model"] is not None]
    assert answer["embedding"] == {"status": "off", "embedded": 0}
    assert "no ctxpkg.embed.model is set" in _reindex().render(answer)
    # and the entries are found
    assert [row["ref"] for row in index_module.match(_base(tmp_path), "orchard", now=NOW)] == ["ep-0001", "ep-0002"]
    assert [row["ref"] for row in index_module.match(_base(tmp_path), "tractor", now=NOW)] == ["ep-0002"]


def test_a_second_run_changes_nothing(tmp_path):
    _fixture(tmp_path)
    reindex = _reindex()
    reindex.reindex(_base(tmp_path), apply=True, now=NOW)
    first = _rows(tmp_path)
    with closing(sqlite3.connect(str(_base(tmp_path) / "index.db"))) as connection:
        events = connection.execute("SELECT count(*) FROM events").fetchone()[0]
        fts = connection.execute("SELECT count(*) FROM entries_fts").fetchone()[0]

    dry = reindex.reindex(_base(tmp_path), now=NOW + 5 * DAY)
    second = reindex.reindex(_base(tmp_path), apply=True, now=NOW + 5 * DAY)

    assert (dry["added"], dry["filled"], dry["entries"]) == (0, 0, 7)
    assert (second["added"], second["filled"], second["changed"], second["indexed"], second["entries"]) == (0, 0, 0, 7, 7)
    assert _rows(tmp_path) == first, "a second run changed a row"
    with closing(sqlite3.connect(str(_base(tmp_path) / "index.db"))) as connection:
        assert connection.execute("SELECT count(*) FROM events").fetchone()[0] == events
        assert connection.execute("SELECT count(*) FROM entries_fts").fetchone()[0] == fts
    assert reindex.render(second).splitlines()[0] == "ctxpkg reindex (applied): 7 entries"


def test_the_life_of_a_row_that_exists_is_never_reset(tmp_path):
    _fixture(tmp_path)
    reindex = _reindex()
    base = _base(tmp_path)
    reindex.reindex(base, apply=True, now=NOW)
    life_module.mark(base, A, "ep-0001", "flag", now=NOW + DAY)
    life_module.mark(base, B, "ep-0001", "permanent", now=NOW + DAY)
    life_module.recall(base, C, "ep-0001", now=NOW + DAY)
    life_module.recall(base, C, "ep-0001", now=NOW + 2 * DAY)
    life_module.mark(base, A, "ep-0002", "normal", reason="superseded by the new feeder", now=NOW + DAY)
    with closing(sqlite3.connect(str(base / "index.db"))) as connection:
        connection.execute("UPDATE entries SET skill='context-store', embed_model='m', vector=x'0000803f'"
                           " WHERE lineage=? AND ref='ep-0001'", (A,))
        connection.commit()
    lived = _rows(tmp_path)
    assert {row["flagged"] for row in lived} == {0, 1} and [row for row in lived if row["expires_at"] is None]
    # a new episode file arrives without a row
    _episode(tmp_path, C, 3, "user: prune the orchard\nassistant: pruned\n", row=False)

    answer = reindex.reindex(base, apply=True, now=NOW + 10 * DAY)

    assert (answer["added"], answer["changed"], answer["indexed"]) == (1, 1, 7)
    after = _rows(tmp_path)
    assert [row for row in after if (row["lineage"], row["ref"]) != (C, "ep-0003")] == lived, (
        "the reindex changed a row that existed")
    new = next(row for row in after if (row["lineage"], row["ref"]) == (C, "ep-0003"))
    assert new["expires_at"] == NOW + 40 * DAY and new["summary"] == "prune the orchard"


def test_an_existing_row_with_an_empty_summary_gets_the_line_and_keeps_its_life(tmp_path):
    base = _base(tmp_path)
    _episode(tmp_path, A, 1, "user: weigh the kitten\nassistant: 2 kg\n")
    index_module.add_entry(base, lineage=A, ref="ep-0001", text="user: weigh the kitten\nassistant: 2 kg\n",
                           created_at=OLD, summary="")
    life_module.mark(base, A, "ep-0001", "flag", now=OLD + DAY)
    with closing(sqlite3.connect(str(base / "index.db"))) as connection:
        connection.execute("UPDATE entries SET embed_model='m', vector=x'0000803f'")
        connection.commit()
    before = _rows(tmp_path)[0]

    answer = _reindex().reindex(base, apply=True, now=NOW)
    again = _reindex().reindex(base, apply=True, now=NOW)

    after = _rows(tmp_path)[0]
    assert (answer["added"], answer["filled"], answer["changed"]) == (0, 1, 1) and again["changed"] == 0
    assert after == {**before, "summary": "weigh the kitten"}
    assert [row["ref"] for row in index_module.match(base, "weigh", now=OLD + 2 * DAY)] == ["ep-0001"]
    assert [row["ref"] for row in index_module.match(base, "kg", now=OLD + 2 * DAY)] == ["ep-0001"]


def test_a_file_that_cannot_be_indexed_is_counted_and_named(tmp_path):
    _fixture(tmp_path)
    base = _base(tmp_path)
    (base / A / "ep-0004.md").write_bytes(b"user: \xff\xfe not utf-8\n")
    outside = tmp_path / "outside.md"
    outside.write_text("user: a file outside the store\n")
    os.symlink(outside, base / B / "ep-0003.md")

    answer = _reindex().reindex(base, apply=True, now=NOW)

    assert sorted(answer["failed"]) == [(f"{A}/ep-0004", "UnicodeDecodeError"), (f"{B}/ep-0003", "refused path")]
    assert (answer["entries"], answer["added"]) == (7, 7) and len(_rows(tmp_path)) == 7
    text = _reindex().render(answer)
    assert "files that could not be indexed: 2" in text and f"{A}/ep-0004 (UnicodeDecodeError)" in text
    assert outside.read_text() == "user: a file outside the store\n"


def test_a_tool_row_written_by_the_cold_prune_is_rebuilt_as_a_tool_entry(tmp_path):
    _episode(tmp_path, A, 1, "the whole output of a build\n", summary="terminal make -> the whole output",
             extra={"kind": "tool", "tool": "terminal", "archive": "~/.hermes/cache/pruned/x_terminal_1.txt",
                    "turn_first": 0, "turn_last": 0})

    _reindex().reindex(_base(tmp_path), apply=True, now=NOW)

    (row,) = _rows(tmp_path)
    assert (row["kind"], row["tool"], row["archive"]) == ("tool", "terminal", "~/.hermes/cache/pruned/x_terminal_1.txt")


def test_with_a_model_set_apply_embeds_through_embed_missing_and_makes_no_other_call(tmp_path, monkeypatch):
    from plugins.context_engine.ctxpkg import embed as embed_module

    _fixture(tmp_path)
    calls = []
    monkeypatch.setattr(embed_module, "embed_missing",
                        lambda base, settings, **kwargs: calls.append(kwargs) or {"status": "ok", "embedded": 7,
                                                                                    "failed": False})
    settings = embed_module.EmbedSettings(url="http://127.0.0.1:9", model="fake-embed")

    dry = _reindex().reindex(_base(tmp_path), now=NOW, embed_settings=settings)
    answer = _reindex().reindex(_base(tmp_path), apply=True, now=NOW, embed_settings=settings)

    assert "embedding" not in dry and len(calls) == 1, "a dry run called the embedding service"
    assert calls[0]["timeout"] == 30.0 and calls[0]["limit"] >= 100_000
    assert "vectors made: 7" in _reindex().render(answer)


# ── the slash command ────────────────────────────────────────────────────────

def test_the_command_is_a_dry_run_unless_apply(tmp_path):
    _fixture(tmp_path)
    handle = _reindex().handle

    dry = handle("reindex")
    assert dry.splitlines()[0].endswith("(dry run, nothing written): 7 entries")
    assert not (_base(tmp_path) / "index.db").exists()
    applied = handle("reindex --apply")
    assert applied.splitlines()[0] == "ctxpkg reindex (applied): 7 entries" and len(_rows(tmp_path)) == 7
    assert _rows(tmp_path)[0]["expires_at"] == pytest.approx(time.time() + 30 * DAY, abs=120)
    for bad in ("", "help", "reindex --force", "delete", "reindex --apply extra"):
        assert handle(bad).startswith("Usage: /context-store reindex"), bad
    assert len(_rows(tmp_path)) == 7


def test_the_plugin_registers_the_command():
    import plugins.context_engine.ctxpkg as ctxpkg_module

    class Collector:
        def __init__(self):
            self.engine, self.commands = None, []

        def register_context_engine(self, engine):
            self.engine = engine

        def register_command(self, name, handler, description="", args_hint=""):
            self.commands.append((name, handler, args_hint))

    collector = Collector()
    ctxpkg_module.register(collector)

    assert collector.engine is not None
    assert collector.commands == [("context-store", _reindex().handle, "reindex [--apply]")]

    class Bare:
        def register_context_engine(self, engine):
            self.engine = engine

    bare = Bare()
    ctxpkg_module.register(bare)                                   # a context with no register_command
    assert bare.engine is not None
