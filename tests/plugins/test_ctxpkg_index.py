"""The ``ctxpkg`` seat index: ``<home>/ctxpkg/index.db`` beside the lineage directories (context store, step 3).

``EpisodeStore.write_episode`` inserts one ``entries`` row and one FTS5 row per episode file. Every lineage of
one home shares the one database. The index is fail-open: a read-only or corrupt ``index.db`` is logged at
DEBUG and ``write_episode`` still writes the file and returns its ref.

The assertions read the database with plain ``sqlite3``, so they hold whatever helper the plugin offers.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import stat
from contextlib import closing

import pytest

from plugins.context_engine.ctxpkg import store as store_module
from plugins.context_engine.ctxpkg.store import EpisodeStore

SESSION_A = "20260101_000000_aaaaaaaa"
SESSION_B = "20260102_000000_bbbbbbbb"
INDEX_LOGGER = "plugins.context_engine.ctxpkg.index"


def _store(tmp_path, monkeypatch, session=SESSION_A):
    """An EpisodeStore whose home is *tmp_path* (never the real Hermes home)."""
    monkeypatch.setattr(store_module, "get_hermes_home", lambda: tmp_path)
    return EpisodeStore.for_session(session, None)


def _db_path(tmp_path):
    return tmp_path / "ctxpkg" / "index.db"


def _query(tmp_path, sql, params=()):
    path = _db_path(tmp_path)
    assert path.is_file(), f"no index database at {path}"
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as connection:
        return connection.execute(sql, params).fetchall()


def _fts_refs(tmp_path, word):
    return _query(
        tmp_path,
        "SELECT e.lineage, e.ref FROM entries_fts JOIN entries e ON e.id = entries_fts.rowid"
        " WHERE entries_fts MATCH ? ORDER BY e.lineage, e.ref",
        (f'"{word}"',),
    )


def _index_debug_records(caplog):
    return [record for record in caplog.records
            if record.name == INDEX_LOGGER and record.levelno == logging.DEBUG]


# ── a written episode is indexed ─────────────────────────────────────────────

def test_written_episode_is_found_by_a_word_from_its_body(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    store.write_episode("user asked about the zeppelinquartz valve\nassistant fixed it",
                        turn_first=1, turn_last=1, summary="valve repair")
    other = store.write_episode("an unrelated body about gardening", turn_first=2, turn_last=2,
                                summary="gardening")

    assert _fts_refs(tmp_path, "zeppelinquartz") == [(SESSION_A, "ep-0001")]
    assert _fts_refs(tmp_path, "gardening") == [(SESSION_A, other)]
    assert _fts_refs(tmp_path, "absentword") == []


def test_entry_row_holds_the_episode_facts(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    text = "body with path /srv/app/main.py and more"
    ref = store.write_episode(text, turn_first=3, turn_last=3, ids=["/srv/app/main.py", "abc1234"],
                              summary="edited main.py", created_at=1_700_000_000.0)

    rows = _query(tmp_path, "SELECT lineage, ref, kind, created_at, flagged, recalls, chars, summary, ids,"
                            " tool, archive, embed_model, vector FROM entries")
    assert rows == [(SESSION_A, ref, "turn", 1_700_000_000.0, 0, 0, len(text), "edited main.py",
                     json.dumps(["/srv/app/main.py", "abc1234"]), None, None, None, None)]
    # the summary and the ids are searchable too, and the FTS rowid is the entry id
    assert _fts_refs(tmp_path, "edited") == [(SESSION_A, ref)]
    assert _fts_refs(tmp_path, "abc1234") == [(SESSION_A, ref)]


def test_database_is_private_wal_and_carries_the_schema(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    store.write_episode("schema probe body", turn_first=1, turn_last=1)

    path = _db_path(tmp_path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert _query(tmp_path, "PRAGMA journal_mode") == [("wal",)]
    names = {name for (name,) in _query(tmp_path, "SELECT name FROM sqlite_master")}
    assert {"entries", "entries_expiry", "entries_fts", "events", "meta"} <= names
    assert _query(tmp_path, "SELECT value FROM meta WHERE key='schema_version'") == [("1",)]
    assert _query(tmp_path, "SELECT count(*) FROM events") == [(0,)]


def test_module_match_quotes_terms_and_returns_the_ref(tmp_path, monkeypatch):
    from plugins.context_engine.ctxpkg import index as index_module

    store = _store(tmp_path, monkeypatch)
    ref = store.write_episode("ran git show 31eb74209e8 in /srv/data/x-y.z", turn_first=1, turn_last=1)

    base = tmp_path / "ctxpkg"
    # punctuation that would be an FTS5 syntax error unquoted
    assert [(row["lineage"], row["ref"]) for row in index_module.match(base, "/srv/data/x-y.z")] == [
        (SESSION_A, ref)]
    assert [(row["lineage"], row["ref"]) for row in index_module.match(base, "31eb74209e8 git")] == [
        (SESSION_A, ref)]
    assert index_module.match(base, "31eb74209e8 absentword") == []
    assert index_module.match(base, "") == []


# ── one database per home ────────────────────────────────────────────────────

def test_two_stores_of_one_home_share_one_database(tmp_path, monkeypatch):
    first = _store(tmp_path, monkeypatch, SESSION_A)
    second = _store(tmp_path, monkeypatch, SESSION_B)
    ref_a = first.write_episode("alphaword lives in lineage a", turn_first=1, turn_last=1)
    ref_b = second.write_episode("betaword lives in lineage b", turn_first=1, turn_last=1)

    # the same ep-NNNN repeats across lineages; the lineage column tells them apart
    assert ref_a == ref_b == "ep-0001"
    assert sorted(path.name for path in (tmp_path / "ctxpkg").iterdir() if path.name.endswith(".db")) == [
        "index.db"]
    assert not (first.root / "index.db").exists() and not (second.root / "index.db").exists()
    assert _query(tmp_path, "SELECT lineage, ref FROM entries ORDER BY lineage") == [
        (SESSION_A, "ep-0001"), (SESSION_B, "ep-0001")]
    assert _fts_refs(tmp_path, "alphaword") == [(SESSION_A, "ep-0001")]
    assert _fts_refs(tmp_path, "betaword") == [(SESSION_B, "ep-0001")]


# ── fail-open ────────────────────────────────────────────────────────────────

@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="a read-only file mode does not stop this user")
def test_read_only_index_leaves_write_episode_returning_its_ref(tmp_path, monkeypatch, caplog):
    store = _store(tmp_path, monkeypatch)
    store.write_episode("firstword before the lock", turn_first=1, turn_last=1)
    path = _db_path(tmp_path)
    os.chmod(path, 0o400)
    try:
        with caplog.at_level(logging.DEBUG, logger=INDEX_LOGGER):
            ref = store.write_episode("secondword after the lock", turn_first=2, turn_last=2,
                                      summary="second")
    finally:
        os.chmod(path, 0o600)

    assert ref == "ep-0002"
    assert store.read(ref) == "secondword after the lock"
    assert [row["ref"] for row in store.index()] == ["ep-0001", "ep-0002"]
    # the index kept what it had and took nothing new; the failure is a DEBUG line, not an exception
    assert _query(tmp_path, "SELECT ref FROM entries") == [("ep-0001",)]
    assert _fts_refs(tmp_path, "secondword") == []
    assert _index_debug_records(caplog), "the index failure was not logged at DEBUG"
    assert not [record for record in caplog.records if record.levelno > logging.DEBUG]


def test_corrupt_index_leaves_write_episode_returning_its_ref(tmp_path, monkeypatch, caplog):
    store = _store(tmp_path, monkeypatch)
    store.ensure()
    path = _db_path(tmp_path)
    garbage = b"this is not a sqlite database\n" * 200
    path.write_bytes(garbage)

    with caplog.at_level(logging.DEBUG, logger=INDEX_LOGGER):
        ref = store.write_episode("body written past a corrupt index", turn_first=1, turn_last=1,
                                  summary="survives")

    assert ref == "ep-0001"
    assert store.read(ref) == "body written past a corrupt index"
    assert store.episode_row(ref)["summary"] == "survives"
    assert path.read_bytes() == garbage, "a corrupt index must be left as found, not rewritten"
    assert _index_debug_records(caplog), "the index failure was not logged at DEBUG"
    assert not [record for record in caplog.records if record.levelno > logging.DEBUG]


def test_an_index_that_raises_never_reaches_the_caller(tmp_path, monkeypatch):
    from plugins.context_engine.ctxpkg import index as index_module

    def boom(*args, **kwargs):
        raise RuntimeError("index exploded")

    store = _store(tmp_path, monkeypatch)
    monkeypatch.setattr(index_module, "add_entry", boom)

    assert store.write_episode("body", turn_first=1, turn_last=1) == "ep-0001"
    assert store.read("ep-0001") == "body"


def test_add_entry_swallows_a_bad_kind_and_a_missing_parent(tmp_path, monkeypatch):
    from plugins.context_engine.ctxpkg import index as index_module

    base = tmp_path / "ctxpkg"
    assert index_module.add_entry(base, lineage="l", ref="ep-0001", text="x", kind="nonsense") is None
    blocker = tmp_path / "file-not-dir"
    blocker.write_text("x")
    assert index_module.add_entry(blocker / "ctxpkg", lineage="l", ref="ep-0001", text="x") is None
    assert isinstance(index_module.add_entry(base, lineage="l", ref="ep-0001", text="x"), int)
