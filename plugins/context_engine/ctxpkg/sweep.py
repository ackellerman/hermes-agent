"""The ``ctxpkg`` sweep: the only code in the plugin that deletes store files.

At most once in 24 hours per seat (``meta.last_sweep_at``), from ``on_session_start`` and after an offload:

* for each expired entry (``expires_at`` at or before ``now``; a permanent entry has none), oldest first and
  at most ``MAX_ROWS`` a run: unlink ``<base>/<lineage>/<ref>.md``, delete the full-text row and the entry
  row, and write one ``expire`` event whose detail names the lineage, the ref and the expiry (never text);
* one rule for directories: a lineage directory is removed when its last episode has expired.

What it refuses, deleting nothing and leaving the row:

* a lineage that is not one plain path component, or a ref that is not ``ep-NNNN``;
* an episode path that is a symlink, or that does not resolve to exactly ``<base>/<lineage>/<ref>.md``
  under the resolved base (so a row can never name a file outside ``<home>/ctxpkg/``, nor another lineage's).

A lineage directory is kept when it still holds an episode file (one the index does not know included), when
the index still holds a row for it, when it holds anything but regular files, or when it is *keep_lineage*
(the running session's own: its ``index.jsonl`` carries the numbers already handed out).

Nothing here raises: ``sweep`` answers a small dict whose ``status`` is ``ok``, ``skipped``, ``absent`` or
``error`` (an index error, logged at DEBUG), and never creates the database.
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
from typing import Any

from . import index as _index

logger = logging.getLogger(__name__)

SWEEP_INTERVAL_SECONDS = 86_400.0
MAX_ROWS = 500
_LINEAGE_RE = re.compile(r"[A-Za-z0-9_.-]+")
_REF_RE = re.compile(r"ep-[0-9]{4}")
_EPISODE_FILE_RE = re.compile(r"ep-[0-9]{4}\.md")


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


def _remove_directory(root: Path, lineage: str) -> bool:
    """Remove the lineage directory when no episode file is left in it; True when it is gone."""
    directory = root / lineage
    try:
        if directory.is_symlink() or not directory.is_dir() or directory.resolve() != directory:
            return False
        with os.scandir(directory) as scan:
            entries = list(scan)
        if any(_EPISODE_FILE_RE.fullmatch(entry.name) or not entry.is_file(follow_symlinks=False)
               for entry in entries):
            return False
        for entry in entries:
            os.unlink(entry.path)
        directory.rmdir()
        return True
    except OSError:
        logger.debug("ctxpkg sweep could not remove the lineage directory %s", lineage, exc_info=True)
        return False


def sweep(base: Path | str, *, now: float | None = None, session_id: str | None = None,
          keep_lineage: str | None = None, limit: int = MAX_ROWS) -> dict[str, Any]:
    """Remove the files and rows of expired entries, unless a sweep ran in the last 24 hours.

    ``ok`` carries ``removed``, ``refused`` (rows whose path was refused), ``failed`` (files that could not
    be unlinked; their rows stay) and ``directories`` (lineage directories removed).
    """
    if not _index.index_path(base).exists():
        return {"status": "absent"}
    try:
        moment = time.time() if now is None else float(now)
        root = Path(base).resolve()
        removed = refused = failed = 0
        touched: list[str] = []
        with closing(_index.connect(base)) as connection:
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
                    connection.execute(
                        "INSERT INTO events (at, entry_id, session_id, action, reason, detail)"
                        " VALUES (?,?,?,'expire',NULL,?)",
                        (moment, entry_id, session_id, json.dumps(
                            {"lineage": lineage, "ref": ref, "kind": kind, "created_at": created_at,
                             "expires_at": expires_at, "file": file_state}, sort_keys=True)))
                    removed += 1
                    if lineage not in touched:
                        touched.append(lineage)
                connection.execute("COMMIT")
            except BaseException:
                with suppress(sqlite3.Error):
                    connection.execute("ROLLBACK")
                raise
            directories = 0
            for lineage in touched:
                if lineage == keep_lineage:
                    continue
                if connection.execute("SELECT 1 FROM entries WHERE lineage=? LIMIT 1", (lineage,)).fetchone():
                    continue
                directories += _remove_directory(root, lineage)
        if refused:
            logger.warning("ctxpkg sweep refused %d expired row(s) whose path is not an episode file inside "
                           "the store; nothing was deleted for them", refused)
        if removed or directories:
            logger.info("ctxpkg sweep removed %d expired entr%s and %d lineage director%s", removed,
                        "y" if removed == 1 else "ies", directories, "y" if directories == 1 else "ies")
        return {"status": "ok", "removed": removed, "refused": refused, "failed": failed,
                "directories": directories}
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
