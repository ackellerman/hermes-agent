"""The ``ctxpkg`` sweep: the only code in the plugin that deletes store files.

At most once in 24 hours per seat (``meta.last_sweep_at``), after a compaction and after the cold pass of an
interactive session, never at a session start (a fork is not yet known as one there):

* for each expired entry (``expires_at`` at or before ``now``; a permanent entry has none), oldest first and
  at most ``MAX_ROWS`` a run: unlink ``<base>/<lineage>/<ref>.md``, delete the full-text row and the entry
  row, and write one ``expire`` event whose detail names the lineage, the ref and the expiry (never text).

It removes episode files and index rows and nothing else. A lineage directory stays when its last episode
has expired, with its ``index.jsonl``
(the ref numbers already handed out: an old reference block must never come to name new content),
``blocks.jsonl`` and ``warm.json``, however long the lineage has been idle; no directory is ever removed.

What it refuses, deleting nothing and leaving the row:

* a lineage that is not one plain path component, or a ref that is not ``ep-NNNN``;
* an episode path that is a symlink, or that does not resolve to exactly ``<base>/<lineage>/<ref>.md``
  under the resolved base (so a row can never name a file outside ``<home>/ctxpkg/``, nor another lineage's).

It waits for a locked database ``BUSY_TIMEOUT_MS`` (a quarter of a second) and no longer: a skipped sweep
costs nothing, the next one does the work.

Nothing here raises: ``sweep`` answers a small dict whose ``status`` is ``ok``, ``skipped``, ``absent`` or
``error`` (an index error, logged at DEBUG), and never creates the database.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import time
from contextlib import closing, suppress
from pathlib import Path
from typing import Any

from . import index as _index

logger = logging.getLogger(__name__)

SWEEP_INTERVAL_SECONDS = 86_400.0
MAX_ROWS = 500
# How long a sweep waits for a locked index.db; a write waits ``index.BUSY_TIMEOUT_MS``.
BUSY_TIMEOUT_MS = 250
_LINEAGE_RE = re.compile(r"[A-Za-z0-9_.-]+")
_REF_RE = re.compile(r"ep-[0-9]{4}")


def _episode_path(root: Path, lineage: Any, ref: Any) -> Path | None:
    """The episode file of ``<lineage>/<ref>`` under the resolved base *root*, or None when it is refused."""
    if not isinstance(lineage, str) or not isinstance(ref, str):
        return None
    if not _LINEAGE_RE.fullmatch(lineage) or lineage in (".", "..") or not _REF_RE.fullmatch(ref):
        return None
    path = root / lineage / f"{ref}.md"
    try:
        if path.is_symlink() or path.resolve() != path:
            return None
    except (OSError, RuntimeError):
        return None
    return path


def _last_sweep(connection: sqlite3.Connection) -> float | None:
    row = connection.execute("SELECT value FROM meta WHERE key='last_sweep_at'").fetchone()
    try:
        return float(row[0]) if row is not None else None
    except (TypeError, ValueError):
        return None


def sweep(base: Path | str, *, now: float | None = None, session_id: str | None = None,
          limit: int = MAX_ROWS) -> dict[str, Any]:
    """Remove the files and rows of expired entries, unless a sweep ran in the last 24 hours.

    ``ok`` carries ``removed``, ``refused`` (rows whose path was refused) and ``failed`` (files that could
    not be unlinked; their rows stay).
    """
    if not _index.index_path(base).exists():
        return {"status": "absent"}
    try:
        moment = time.time() if now is None else float(now)
        root = Path(base).resolve()
        removed = refused = failed = 0
        with closing(_index.connect(base, busy_timeout_ms=BUSY_TIMEOUT_MS)) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                last = _last_sweep(connection)
                if last is not None and 0 <= moment - last < SWEEP_INTERVAL_SECONDS:
                    connection.execute("ROLLBACK")
                    return {"status": "skipped", "last_sweep_at": last}
                connection.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('last_sweep_at', ?)",
                                   (repr(moment),))
                rows = connection.execute(
                    "SELECT id, lineage, ref, kind, created_at, expires_at FROM entries"
                    " WHERE expires_at IS NOT NULL AND expires_at <= ? ORDER BY expires_at, id",
                    (moment,)).fetchall()
                for entry_id, lineage, ref, kind, created_at, expires_at in rows:
                    if removed >= max(0, int(limit)):
                        break
                    path = _episode_path(root, lineage, ref)
                    if path is None:
                        refused += 1
                        continue
                    try:
                        path.unlink()
                        file_state = "removed"
                    except FileNotFoundError:
                        file_state = "missing"
                    except OSError:
                        failed += 1
                        logger.debug("ctxpkg sweep could not unlink %s/%s", lineage, ref, exc_info=True)
                        continue
                    connection.execute("DELETE FROM entries_fts WHERE rowid=?", (entry_id,))
                    connection.execute("DELETE FROM entries WHERE id=?", (entry_id,))
                    try:  # the event is a record of the removal: a failing write of it does not undo one
                        connection.execute(
                            "INSERT INTO events (at, entry_id, session_id, action, reason, detail)"
                            " VALUES (?,?,?,'expire',NULL,?)",
                            (moment, entry_id, session_id, json.dumps(
                                {"lineage": lineage, "ref": ref, "kind": kind, "created_at": created_at,
                                 "expires_at": expires_at, "file": file_state}, sort_keys=True)))
                    except sqlite3.Error:
                        logger.debug("ctxpkg expire event not written for %s/%s", lineage, ref, exc_info=True)
                    removed += 1
                connection.execute("COMMIT")
            except BaseException:
                with suppress(sqlite3.Error):
                    connection.execute("ROLLBACK")
                raise
        if refused:
            logger.warning("ctxpkg sweep refused %d expired row(s) whose path is not an episode file inside "
                           "the store; nothing was deleted for them", refused)
        if removed:
            logger.info("ctxpkg sweep removed %d expired entr%s", removed, "y" if removed == 1 else "ies")
        return {"status": "ok", "removed": removed, "refused": refused, "failed": failed}
    except Exception:
        logger.debug("ctxpkg sweep failed", exc_info=True)
        return {"status": "error"}


def expired(base: Path | str, lineage: str, ref: str) -> dict[str, Any] | None:
    """What the newest ``expire`` event says about a swept ``<lineage>/<ref>``, or None when there is none."""
    if not _index.index_path(base).exists():
        return None
    try:
        with closing(_index.connect(base)) as connection:
            row = connection.execute(
                "SELECT at, json_extract(detail, '$.expires_at') FROM events WHERE action='expire'"
                " AND json_extract(detail, '$.lineage')=? AND json_extract(detail, '$.ref')=?"
                " ORDER BY id DESC LIMIT 1", (lineage, ref)).fetchone()
        if row is None:
            return None
        return {"lineage": lineage, "ref": ref, "expires_at": row[1], "swept_at": row[0]}
    except Exception:
        logger.debug("ctxpkg expire-event read failed for %s/%s", lineage, ref, exc_info=True)
        return None
