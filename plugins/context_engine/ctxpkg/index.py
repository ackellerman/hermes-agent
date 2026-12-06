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
# An episode-named file larger than this is never read into memory by the reindex or the embedding pass.
MAX_EPISODE_BYTES = 20 * 1024 * 1024
DAY_SECONDS = 86_400.0
# ``ctxpkg.expire_days``: how long an entry lives from its creation when nothing extends it. A setting
# outside ``EXPIRE_DAYS_MIN``..``EXPIRE_DAYS_MAX`` is not clamped: it is replaced by the default.
EXPIRE_DAYS = 30
EXPIRE_DAYS_MIN = 1
EXPIRE_DAYS_MAX = 3650


def expire_days_value(value: Any) -> float:
    """*value* as a number of days, or ``EXPIRE_DAYS`` (30): None is the default, and anything that is not a
    number from 1 to 3650 (0, 0.5, a negative number, 3651, 1e308, a 400-digit integer, NaN, an infinity,
    a bool, text) falls back to it with a WARNING. An entry is never created already expired, never with
    an expiry no date can show, and never by accident without an end."""
    if value is None:
        return float(EXPIRE_DAYS)
    # NaN fails both comparisons; an integer too large for a float is compared as an integer.
    if (not isinstance(value, bool) and isinstance(value, (int, float))
            and EXPIRE_DAYS_MIN <= value <= EXPIRE_DAYS_MAX):
        return float(value)
    logger.warning("ctxpkg.expire_days must be a number of days from %d to %d, got %s; using %d",
                   EXPIRE_DAYS_MIN, EXPIRE_DAYS_MAX, _shown(value), EXPIRE_DAYS)
    return float(EXPIRE_DAYS)


def _shown(value: Any) -> str:
    """*value* as a log line may echo it: its type for a number too long to print, else 80 chars of repr."""
    try:
        text = repr(value)
    except Exception:
        return f"<{type(value).__name__}>"
    return text if len(text) <= 80 else f"{text[:77]}..."
_OPEN_RETRY_SECONDS = 0.02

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


# One plain path component (never "." or ".."), and exactly ep-<four ASCII digits>.
LINEAGE_RE = re.compile(r"[A-Za-z0-9_.-]+")
REF_RE = re.compile(r"ep-[0-9]{4}")


def episode_file(base: Path | str, lineage: Any, ref: Any) -> Path | None:
    """The episode file of ``<lineage>/<ref>`` for reading, or None when the pair is refused.

    Refused before any path is built: a lineage that is not one plain path component, a ref that is not
    ``ep-NNNN``. Refused after: a symlinked file, or a path that does not resolve to exactly
    ``<base>/<lineage>/<ref>.md`` under the resolved base. The file need not exist.
    """
    if not isinstance(lineage, str) or not isinstance(ref, str):
        return None
    if not LINEAGE_RE.fullmatch(lineage) or lineage in (".", "..") or not REF_RE.fullmatch(ref):
        return None
    try:
        path = Path(base).resolve() / lineage / f"{ref}.md"
        if path.is_symlink() or path.resolve() != path:
            return None
    except (OSError, RuntimeError):
        return None
    return path


def connect(base: Path | str, busy_timeout_ms: int | None = None) -> sqlite3.Connection:
    """Open (creating when missing) the seat's index and make sure the schema is there.

    Raises on any failure; ``add_entry`` and ``match`` are the fail-open callers. The file is created 0600
    before SQLite opens it, and SQLite gives the ``-wal`` and ``-shm`` files the same mode.

    The first switch to WAL and the schema's creation are retried while the database is locked, for up to
    the busy timeout: the busy handler does not cover ``PRAGMA journal_mode=WAL``, so two processes opening
    a database that does not exist yet would otherwise lose a row. *busy_timeout_ms* replaces the default
    ``BUSY_TIMEOUT_MS`` for this connection (the sweep waits far less than a write does).
    """
    wait_ms = BUSY_TIMEOUT_MS if busy_timeout_ms is None else max(0, int(busy_timeout_ms))
    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    path = index_path(base)
    if not path.exists():
        with suppress(FileExistsError):
            os.close(os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, _FILE_MODE))
    deadline = time.monotonic() + wait_ms / 1000.0
    while True:
        connection = sqlite3.connect(str(path), timeout=wait_ms / 1000.0, isolation_level=None)
        try:
            connection.execute(f"PRAGMA busy_timeout={wait_ms}")
            if str(connection.execute("PRAGMA journal_mode").fetchone()[0]).lower() != "wal":
                connection.execute("PRAGMA journal_mode=WAL")
            _ensure_schema(connection)
            return connection
        except BaseException as exc:
            connection.close()
            if not is_locked_error(exc) or time.monotonic() >= deadline:
                raise
        time.sleep(_OPEN_RETRY_SECONDS)


def is_locked_error(exc: BaseException) -> bool:
    """True for SQLite's "database is locked" and "database is busy" errors."""
    if not isinstance(exc, sqlite3.OperationalError):
        return False
    text = str(exc).lower()
    return "locked" in text or "busy" in text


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
              ids: Iterable[str] = (), tool: str | None = None, archive: str | None = None,
              outcome: dict[str, Any] | None = None, offload_event: bool = False,
              session_id: str | None = None) -> int | None:
    """Insert the entry row and its FTS row for one episode file; returns the entry id, or None on any error.

    Never raises: an index error is logged at DEBUG. A caller that needs to know why passes a dict as
    *outcome*: its ``status`` becomes ``ok``, ``locked`` (the busy timeout ran out) or ``error``.

    A row already present for ``(lineage, ref)`` keeps its id and its life (``created_at``, ``expires_at``,
    ``flagged``, ``recalls``, ``last_recall_at``, ``skill``, and with the id its events); its text columns and
    its FTS row are replaced, and its vector is cleared because it was made from the old text.

    A new entry is created with an expiry: *expires_at* when given, else ``created_at`` plus *expire_days*
    (``EXPIRE_DAYS`` when None). Only ``life.mark(level="permanent")`` removes an expiry. Its id is above
    every id an event names, so the events of a swept entry never come to point at a new one.

    With *offload_event* a NEW entry also gets one ``offload`` event: the entry's id, *session_id* (the
    session whose compaction or cold prune stored it), its creation time, and a detail of ``kind``,
    ``lineage``, ``ref`` and ``chars`` (no entry text). A row that already exists gets none, and neither
    does a reindex, which stores nothing new. The event is a measurement and is written best effort,
    after the entry's two rows are committed: a failing event write is logged at DEBUG and costs the
    entry nothing (it is still found by a search and still swept).
    """
    try:
        if kind not in KINDS:
            raise ValueError(f"unknown entry kind {kind!r}")
        created_at = time.time() if created_at is None else float(created_at)
        if expires_at is None:
            days = expire_days_value(expire_days)
            expires_at = created_at + days * DAY_SECONDS
        id_list = [str(value) for value in ids]
        summary = summary if isinstance(summary, str) else ""
        with closing(connect(base)) as connection:
            connection.execute("BEGIN IMMEDIATE")
            event: tuple[Any, ...] | None = None
            try:
                ids_json = json.dumps(id_list, ensure_ascii=False)
                known = connection.execute("SELECT id FROM entries WHERE lineage=? AND ref=?",
                                           (lineage, ref)).fetchone()
                if known is not None:
                    entry_id = int(known[0])
                    connection.execute("DELETE FROM entries_fts WHERE rowid=?", (entry_id,))
                    connection.execute(
                        "UPDATE entries SET kind=?, chars=?, summary=?, ids=?, tool=?, archive=?,"
                        " embed_model=NULL, vector=NULL WHERE id=?",
                        (kind, len(text), summary, ids_json, tool, archive, entry_id))
                else:
                    highest = connection.execute(
                        "SELECT max(n) FROM (SELECT max(id) AS n FROM entries"
                        " UNION ALL SELECT max(entry_id) FROM events)").fetchone()[0]
                    entry_id = int(highest or 0) + 1
                    connection.execute(
                        "INSERT INTO entries (id, lineage, ref, kind, created_at, expires_at, chars, summary,"
                        " ids, tool, archive) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        (entry_id, lineage, ref, kind, created_at, float(expires_at), len(text), summary,
                         ids_json, tool, archive))
                    if offload_event:
                        event = (created_at, entry_id, session_id or None, "offload", None, json.dumps(
                            {"kind": kind, "lineage": lineage, "ref": ref, "chars": len(text)}, sort_keys=True))
                connection.execute("INSERT INTO entries_fts (rowid, summary, ids, body) VALUES (?,?,?,?)",
                                   (entry_id, summary, " ".join(id_list), text))
                connection.execute("COMMIT")
            except BaseException:
                with suppress(sqlite3.Error):
                    connection.execute("ROLLBACK")
                raise
            if event is not None:
                try:  # its own statement, after the entry is safe: the event never costs the entry its rows
                    connection.execute(
                        "INSERT INTO events (at, entry_id, session_id, action, reason, detail)"
                        " VALUES (?,?,?,?,?,?)", event)
                except Exception:
                    logger.debug("ctxpkg offload event not written for %s/%s", lineage, ref, exc_info=True)
        if outcome is not None:
            outcome["status"] = "ok"
        return entry_id
    except Exception as exc:
        logger.debug("ctxpkg index write failed for %s/%s; the episode file is unaffected", lineage, ref,
                     exc_info=True)
        if outcome is not None:
            outcome["status"] = "locked" if is_locked_error(exc) else "error"
        return None


def add_event(base: Path | str, action: str, *, session_id: str | None = None, reason: str | None = None,
              detail: dict[str, Any] | None = None, entry_id: int | None = None, now: float | None = None,
              busy_timeout_ms: int | None = None, outcome: dict[str, Any] | None = None) -> bool:
    """Append one ``events`` row that belongs to no life change (``native_fallback``); True when written.

    Never raises: an index error is logged at DEBUG. *detail* is stored as JSON and must hold no entry text.
    *busy_timeout_ms* replaces the write's 5-second wait for a locked database; a dict passed as *outcome*
    gets ``status``: ``ok``, ``locked`` or ``error``.
    """
    try:
        with closing(connect(base, busy_timeout_ms)) as connection:
            connection.execute(
                "INSERT INTO events (at, entry_id, session_id, action, reason, detail) VALUES (?,?,?,?,?,?)",
                (time.time() if now is None else float(now), entry_id, session_id, action, reason,
                 json.dumps(detail or {}, sort_keys=True)))
        if outcome is not None:
            outcome["status"] = "ok"
        return True
    except Exception as exc:
        logger.debug("ctxpkg event %s not written", action, exc_info=True)
        if outcome is not None:
            outcome["status"] = "locked" if is_locked_error(exc) else "error"
        return False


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
