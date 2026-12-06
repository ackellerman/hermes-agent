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
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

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


# ── review notes on step 3 ───────────────────────────────────────────────────

DAY = 86_400.0
T0 = 1_800_000_000.0
_RACE_WORKER = """
import importlib.util, sys, time
spec = importlib.util.spec_from_file_location("ctxpkg_index_race", sys.argv[1])
index = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = index
spec.loader.exec_module(index)
base, lineage, go, count = sys.argv[2], sys.argv[3], float(sys.argv[4]), int(sys.argv[5])
time.sleep(max(0.0, go - time.time()))
lost = sum(index.add_entry(base, lineage=lineage, ref="ep-%04d" % n, text="body %d" % n) is None
           for n in range(1, count + 1))
print(lost)
"""


def test_two_processes_opening_a_new_database_lose_no_row(tmp_path):
    """N1: both processes cold-start on an ``index.db`` that does not exist yet; 20 runs, no row lost."""
    from plugins.context_engine.ctxpkg import index as index_module

    worker = tmp_path / "race_worker.py"
    worker.write_text(_RACE_WORKER)
    runs, per_process = 20, 5
    lost_runs = []
    for run in range(runs):
        base = tmp_path / f"home-{run}" / "ctxpkg"
        go = time.time() + 0.4
        processes = [subprocess.Popen(
            [sys.executable, "-B", str(worker), index_module.__file__, str(base), lineage, repr(go),
             str(per_process)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            for lineage in ("lineage-a", "lineage-b")]
        outputs = [process.communicate(timeout=60) for process in processes]
        assert [process.returncode for process in processes] == [0, 0], outputs
        with closing(sqlite3.connect(str(base / "index.db"))) as connection:
            rows = connection.execute("SELECT count(*) FROM entries").fetchone()[0]
        reported = sum(int(out.strip()) for out, _ in outputs)
        if rows != 2 * per_process or reported:
            lost_runs.append((run, rows, reported))

    assert lost_runs == [], f"rows lost on a cold start in {len(lost_runs)} of {runs} runs: {lost_runs}"


def _life_row(tmp_path, lineage=SESSION_A, ref="ep-0001"):
    rows = _query(tmp_path, "SELECT id, created_at, expires_at, flagged, recalls, last_recall_at, skill, chars,"
                            " summary, embed_model, vector FROM entries WHERE lineage=? AND ref=?", (lineage, ref))
    assert len(rows) == 1
    return dict(zip(("id", "created_at", "expires_at", "flagged", "recalls", "last_recall_at", "skill", "chars",
                     "summary", "embed_model", "vector"), rows[0]))


def test_rewriting_a_ref_keeps_its_life(tmp_path):
    """N2: a second ``add_entry`` for one (lineage, ref) replaces the text and keeps the entry's life."""
    from plugins.context_engine.ctxpkg import index as index_module
    from plugins.context_engine.ctxpkg import life

    base = tmp_path / "ctxpkg"
    index_module.add_entry(base, lineage="other", ref="ep-0001", text="a neighbour", created_at=T0)
    first = index_module.add_entry(base, lineage=SESSION_A, ref="ep-0001", text="the oldword body",
                                   summary="old summary", created_at=T0)
    assert life.recall(base, SESSION_A, "ep-0001", now=T0 + 20 * DAY, session_id="s")["status"] == "ok"
    assert life.mark(base, SESSION_A, "ep-0001", "flag", skill="some-skill", now=T0 + 21 * DAY)["status"] == "ok"
    with closing(sqlite3.connect(str(base / "index.db"))) as connection:
        connection.execute("UPDATE entries SET embed_model='m', vector=x'00000000' WHERE id=?", (first,))
        connection.commit()
    before = _life_row(tmp_path)

    second = index_module.add_entry(base, lineage=SESSION_A, ref="ep-0001", text="the newword body is longer",
                                    summary="new summary", created_at=T0 + 25 * DAY)

    assert second == first
    after = _life_row(tmp_path)
    life_keys = ("id", "created_at", "expires_at", "flagged", "recalls", "last_recall_at", "skill")
    assert {key: after[key] for key in life_keys} == {key: before[key] for key in life_keys}
    assert (after["expires_at"], after["flagged"], after["recalls"], after["skill"]) == (
        T0 + 111 * DAY, 1, 1, "some-skill")
    # the text is the new one, once; the vector of the old text is gone
    assert (after["chars"], after["summary"]) == (len("the newword body is longer"), "new summary")
    assert (after["embed_model"], after["vector"]) == (None, None)
    assert _fts_refs(tmp_path, "oldword") == []
    assert _fts_refs(tmp_path, "newword") == [(SESSION_A, "ep-0001")]
    assert _query(tmp_path, "SELECT count(*) FROM entries") == [(2,)]
    assert _query(tmp_path, "SELECT count(*) FROM entries_fts_docsize") == [(2,)]
    assert _query(tmp_path, "SELECT DISTINCT entry_id FROM events") == [(first,)]


def test_rewriting_a_permanent_or_degraded_ref_keeps_that_too(tmp_path):
    from plugins.context_engine.ctxpkg import index as index_module
    from plugins.context_engine.ctxpkg import life

    base = tmp_path / "ctxpkg"
    reason = "superseded by the corrected run in ep-0009"
    permanent = index_module.add_entry(base, lineage=SESSION_A, ref="ep-0001", text="one", created_at=T0)
    degraded = index_module.add_entry(base, lineage=SESSION_A, ref="ep-0002", text="two", created_at=T0)
    life.mark(base, SESSION_A, "ep-0001", "permanent", now=T0 + DAY)
    life.mark(base, SESSION_A, "ep-0002", "flag", now=T0 + DAY)
    life.mark(base, SESSION_A, "ep-0002", "normal", reason=reason, now=T0 + 2 * DAY)

    assert index_module.add_entry(base, lineage=SESSION_A, ref="ep-0001", text="one again",
                                  created_at=T0 + 3 * DAY) == permanent
    assert index_module.add_entry(base, lineage=SESSION_A, ref="ep-0002", text="two again",
                                  created_at=T0 + 3 * DAY, expire_days=7) == degraded

    assert _life_row(tmp_path, ref="ep-0001")["expires_at"] is None
    assert _life_row(tmp_path, ref="ep-0002")["expires_at"] == T0 + 32 * DAY
    assert _query(tmp_path, "SELECT entry_id, reason FROM events WHERE action='degrade'") == [(degraded, reason)]


def test_a_new_entry_never_takes_the_id_of_a_swept_one(tmp_path, monkeypatch):
    """N2: the dead entry's events must not come to point at a new entry."""
    from plugins.context_engine.ctxpkg import index as index_module
    from plugins.context_engine.ctxpkg import sweep

    store = _store(tmp_path, monkeypatch)
    store.write_episode("kept body", turn_first=1, turn_last=1, created_at=T0 + 20 * DAY)
    store.write_episode("swept body", turn_first=2, turn_last=2, created_at=T0)
    (swept_id,), = _query(tmp_path, "SELECT id FROM entries WHERE ref='ep-0002'")
    assert sweep.sweep(tmp_path / "ctxpkg", now=T0 + 31 * DAY)["removed"] == 1

    new_ref = store.write_episode("new body", turn_first=3, turn_last=3, created_at=T0 + 31 * DAY)
    direct = index_module.add_entry(tmp_path / "ctxpkg", lineage="other", ref="ep-0001", text="x")

    (new_id,), = _query(tmp_path, "SELECT id FROM entries WHERE ref=?", (new_ref,))
    assert swept_id not in (new_id, direct) and new_id != direct
    assert _query(tmp_path, "SELECT entry_id FROM events WHERE action='expire'") == [(swept_id,)]


def test_a_quote_inside_a_query_separates_terms_and_is_no_syntax_error(tmp_path, monkeypatch, caplog):
    """N3: a double quote can never reach FTS5 inside a term."""
    from plugins.context_engine.ctxpkg import index as index_module

    store = _store(tmp_path, monkeypatch)
    ref = store.write_episode("she said hello to the zeppelinquartz valve", turn_first=1, turn_last=1)
    base = tmp_path / "ctxpkg"

    with caplog.at_level(logging.DEBUG, logger=INDEX_LOGGER):
        for query in ('said "hello"', 'zeppelinquartz"valve', '"', 'hello"', '""hello""'):
            expected = [] if query == '"' else [(SESSION_A, ref)]
            assert [(row["lineage"], row["ref"]) for row in index_module.match(base, query)] == expected, query
    assert index_module.fts_query('say "hi there" x"y') == '"say" "hi" "there" "x" "y"'
    assert not caplog.records, "a quoted query reached FTS5 as a syntax error"


def test_match_returns_the_best_first_and_at_most_limit(tmp_path, monkeypatch):
    """N3: ``bm25`` order and the limit."""
    from plugins.context_engine.ctxpkg import index as index_module

    store = _store(tmp_path, monkeypatch)
    filler = " and some other plain words to fill the body out" * 3
    weak = store.write_episode("kumquat once" + filler, turn_first=1, turn_last=1)
    strong = store.write_episode("kumquat kumquat kumquat kumquat" + filler, turn_first=2, turn_last=2)
    middle = store.write_episode("kumquat kumquat" + filler, turn_first=3, turn_last=3)
    base = tmp_path / "ctxpkg"

    assert [row["ref"] for row in index_module.match(base, "kumquat")] == [strong, middle, weak]
    assert [row["ref"] for row in index_module.match(base, "kumquat", limit=2)] == [strong, middle]
    assert [row["ref"] for row in index_module.match(base, "kumquat", limit=1)] == [strong]
    assert [row["ref"] for row in index_module.match(base, "kumquat", limit=0)] == [strong]


def test_kind_tool_archive_and_expiry_reach_the_row(tmp_path):
    """N3: the columns a tool-output entry needs are written as given."""
    from plugins.context_engine.ctxpkg import index as index_module

    base = tmp_path / "ctxpkg"
    entry_id = index_module.add_entry(base, lineage=SESSION_A, ref="ep-0001", text="tool output", kind="tool",
                                      tool="terminal", archive="cache/pruned/x.json", created_at=T0,
                                      expires_at=T0 + 5 * DAY)

    assert isinstance(entry_id, int)
    assert _query(tmp_path, "SELECT id, kind, tool, archive, created_at, expires_at FROM entries") == [
        (entry_id, "tool", "terminal", "cache/pruned/x.json", T0, T0 + 5 * DAY)]


def test_a_locked_index_is_paid_once_per_store_and_warned_once(tmp_path, monkeypatch, caplog):
    """N4: one compaction (one store object) waits for a locked index once, then skips it, and says so once."""
    from plugins.context_engine.ctxpkg import index as index_module

    timeout_s = 0.4
    monkeypatch.setattr(index_module, "BUSY_TIMEOUT_MS", int(timeout_s * 1000))
    store = _store(tmp_path, monkeypatch)
    store.write_episode("written before the lock", turn_first=1, turn_last=1)
    holder = sqlite3.connect(str(_db_path(tmp_path)), isolation_level=None)
    holder.execute("BEGIN EXCLUSIVE")
    try:
        with caplog.at_level(logging.DEBUG):
            started = time.monotonic()
            first = store.write_episode("lockedone body", turn_first=2, turn_last=2)
            first_took = time.monotonic() - started
            started = time.monotonic()
            later = [store.write_episode(f"lockedmore body {number}", turn_first=3, turn_last=3)
                     for number in range(3)]
            later_took = time.monotonic() - started
    finally:
        holder.execute("ROLLBACK")
        holder.close()

    # every episode is written, whatever the index does
    assert [first, *later] == ["ep-0002", "ep-0003", "ep-0004", "ep-0005"]
    assert all(store.read(ref) for ref in [first, *later])
    # the stall is paid once, bounded by the busy timeout, and not again by this store
    assert timeout_s * 0.9 <= first_took < timeout_s * 3 + 1.0
    assert later_took < timeout_s, f"three later writes took {later_took:.2f}s: the lock was waited for again"
    warnings = [record for record in caplog.records if record.levelno >= logging.WARNING]
    assert len(warnings) == 1, [record.getMessage() for record in warnings]
    assert "locked" in warnings[0].getMessage() and warnings[0].levelno == logging.WARNING
    assert _query(tmp_path, "SELECT ref FROM entries") == [("ep-0001",)]
    # a later compaction is a new store object: it indexes again
    again = _store(tmp_path, monkeypatch)
    ref = again.write_episode("afterlock body", turn_first=4, turn_last=4)
    assert _fts_refs(tmp_path, "afterlock") == [(SESSION_A, ref)]
    assert Path(_db_path(tmp_path)).is_file()
