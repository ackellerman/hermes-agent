"""The ``ctxpkg`` seat index: one SQLite database beside the lineage directories.

``<HERMES_HOME>/ctxpkg/index.db`` (mode 0600, WAL, 5-second busy timeout) holds one ``entries`` row per
episode file of every lineage of the seat, one contentless FTS5 row over its summary, ids and full text
(``rowid`` = ``entries.id``), an ``events`` table and a ``meta`` table. The episode files stay the source
of truth for text; this database is what search and the entry lifecycle read.

Several processes of one seat (gateway, CLI, cron) may open the file, and SQLite's own locking is the only
coordination between them: every call here opens its own connection and closes it.

The life of an entry (expiry, recall extension, flag, permanent, degrade) is ``life.py``; reads here filter
on the expiry. ``sweep.py`` removes what has expired, and is the only code that deletes a store file.

Every write is fail-open. ``add_entry`` logs an index error at DEBUG and returns ``None``; it never raises,
so a compaction, a prune or a turn never fails on the index. Stdlib only: this module imports nothing from
Hermes, so a self-check can load it by file path under any interpreter.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import time
from contextlib import closing, suppress
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)

INDEX_NAME = "index.db"
SCHEMA_VERSION = 1
BUSY_TIMEOUT_MS = 5000
_FILE_MODE = 0o600
KINDS = ("turn", "tool")
DAY_SECONDS = 86_400.0
# ``ctxpkg.expire_days``: how long an entry lives from its creation when nothing extends it.
EXPIRE_DAYS = 30

SCHEMA = (
    """CREATE TABLE IF NOT EXISTS entries (
  id INTEGER PRIMARY KEY,
  lineage TEXT NOT NULL,
  ref TEXT NOT NULL,
  kind TEXT NOT NULL,
  created_at REAL NOT NULL,
  expires_at REAL,
  flagged INTEGER NOT NULL DEFAULT 0,
  recalls INTEGER NOT NULL DEFAULT 0,
  last_recall_at REAL,
  skill TEXT,
  chars INTEGER NOT NULL,
  summary TEXT NOT NULL DEFAULT '',
  ids TEXT NOT NULL DEFAULT '[]',
  tool TEXT,
  archive TEXT,
  embed_model TEXT,
  vector BLOB,
  UNIQUE (lineage, ref)
)""",
    "CREATE INDEX IF NOT EXISTS entries_expiry ON entries (expires_at)",
    """CREATE VIRTUAL TABLE IF NOT EXISTS entries_fts USING fts5(
  summary, ids, body, content='', contentless_delete=1, tokenize='unicode61 remove_diacritics 2')""",
    """CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY, at REAL NOT NULL, entry_id INTEGER, session_id TEXT,
  action TEXT NOT NULL,
  reason TEXT,
  detail TEXT
)""",
    "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)",
)

# A keyword term: a run of characters that are neither whitespace nor a double quote. Each is quoted for
# FTS5, so a path, a sha or an id with punctuation is a phrase and never an FTS5 syntax error.
_TERM_RE = re.compile(r'[^\s"]+')


def index_path(base: Path | str) -> Path:
    """The database path for the seat whose ``ctxpkg`` directory is *base*."""
    return Path(base) / INDEX_NAME


def connect(base: Path | str) -> sqlite3.Connection:
    """Open (creating when missing) the seat's index and make sure the schema is there.

    Raises on any failure; ``add_entry`` and ``match`` are the fail-open callers. The file is created 0600
    before SQLite opens it, and SQLite gives the ``-wal`` and ``-shm`` files the same mode.
    """
    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    path = index_path(base)
    if not path.exists():
        with suppress(FileExistsError):
            os.close(os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, _FILE_MODE))
    connection = sqlite3.connect(str(path), timeout=BUSY_TIMEOUT_MS / 1000.0, isolation_level=None)
    try:
        connection.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
        connection.execute("PRAGMA journal_mode=WAL")
        _ensure_schema(connection)
    except BaseException:
        connection.close()
        raise
    return connection


def _ensure_schema(connection: sqlite3.Connection) -> None:
    try:
        row = connection.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
    except sqlite3.OperationalError as exc:
        if "no such table" not in str(exc):
            raise
        row = None
    if row is not None:
        return
    connection.execute("BEGIN IMMEDIATE")
    try:
        for statement in SCHEMA:
            connection.execute(statement)
        connection.execute("INSERT OR IGNORE INTO meta (key, value) VALUES ('schema_version', ?)",
                           (str(SCHEMA_VERSION),))
        connection.execute("COMMIT")
    except BaseException:
        with suppress(sqlite3.Error):
            connection.execute("ROLLBACK")
        raise


def add_entry(base: Path | str, *, lineage: str, ref: str, text: str, kind: str = "turn",
              created_at: float | None = None, expires_at: float | None = None,
              expire_days: float | None = None, summary: str = "",
              ids: Iterable[str] = (), tool: str | None = None, archive: str | None = None) -> int | None:
    """Insert the entry row and its FTS row for one episode file; returns the entry id, or None on any error.

    Never raises: an index error is logged at DEBUG. A row already present for ``(lineage, ref)`` is replaced
    (its FTS row with it): the store refuses to overwrite an episode file, so such a row names a file that is
    gone.

    Every entry is created with an expiry: *expires_at* when given, else ``created_at`` plus *expire_days*
    (``EXPIRE_DAYS`` when None). Only ``life.mark(level="permanent")`` removes an expiry.
    """
    try:
        if kind not in KINDS:
            raise ValueError(f"unknown entry kind {kind!r}")
        created_at = time.time() if created_at is None else float(created_at)
        if expires_at is None:
            days = EXPIRE_DAYS if expire_days is None else float(expire_days)
            if not days > 0:
                raise ValueError(f"expire_days must be positive, got {expire_days!r}")
            expires_at = created_at + days * DAY_SECONDS
        id_list = [str(value) for value in ids]
        summary = summary if isinstance(summary, str) else ""
        with closing(connect(base)) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                for (stale,) in connection.execute(
                        "SELECT id FROM entries WHERE lineage=? AND ref=?", (lineage, ref)).fetchall():
                    connection.execute("DELETE FROM entries_fts WHERE rowid=?", (stale,))
                    connection.execute("DELETE FROM entries WHERE id=?", (stale,))
                cursor = connection.execute(
                    "INSERT INTO entries (lineage, ref, kind, created_at, expires_at, chars, summary, ids,"
                    " tool, archive) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (lineage, ref, kind, created_at, float(expires_at), len(text), summary,
                     json.dumps(id_list, ensure_ascii=False), tool, archive))
                entry_id = int(cursor.lastrowid or 0)
                connection.execute("INSERT INTO entries_fts (rowid, summary, ids, body) VALUES (?,?,?,?)",
                                   (entry_id, summary, " ".join(id_list), text))
                connection.execute("COMMIT")
            except BaseException:
                with suppress(sqlite3.Error):
                    connection.execute("ROLLBACK")
                raise
        return entry_id
    except Exception:
        logger.debug("ctxpkg index write failed for %s/%s; the episode file is unaffected", lineage, ref,
                     exc_info=True)
        return None


def fts_query(text: str) -> str:
    """*text* as an FTS5 query: every term quoted, all required."""
    return " ".join(f'"{term}"' for term in _TERM_RE.findall(text or ""))


def match(base: Path | str, query: str, limit: int = 30, now: float | None = None) -> list[dict[str, Any]]:
    """Live entries whose summary, ids or text match every term of *query*, best ``bm25`` first.

    An entry whose expiry is at or before *now* (the wall clock when None) is not returned, swept or not.
    Returns ``[]`` on an empty query, a missing database or any index error (logged at DEBUG).
    """
    expression = fts_query(query)
    if not expression or not index_path(base).exists():
        return []
    try:
        with closing(connect(base)) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                "SELECT e.id, e.lineage, e.ref, e.kind, e.created_at, e.expires_at, e.flagged, e.recalls,"
                " e.skill, e.chars, e.summary"
                " FROM entries_fts JOIN entries e ON e.id = entries_fts.rowid"
                " WHERE entries_fts MATCH ? AND (e.expires_at IS NULL OR e.expires_at > ?)"
                " ORDER BY bm25(entries_fts) LIMIT ?",
                (expression, time.time() if now is None else float(now), max(1, int(limit)))).fetchall()
        return [dict(row) for row in rows]
    except Exception:
        logger.debug("ctxpkg index search failed", exc_info=True)
        return []
