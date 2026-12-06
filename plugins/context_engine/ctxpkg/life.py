"""The life of a ``ctxpkg`` store entry: expiry, recall extension, flag, permanent and degrade.

Rules (``now`` is the injected clock; ``expire_days`` is ``ctxpkg.expire_days``, 30):

==========================================  =====================================================
created (``index.add_entry``)               ``created_at + expire_days``
first recall                                ``max(current, now + expire_days)``, ``recalls = 1``
second and later recall                     ``max(current, now + LONG_DAYS)``
``mark(level="flag")``                      ``flagged = 1``, ``max(current, now + LONG_DAYS)``
``mark(level="permanent")``                 no expiry (``NULL``)
``mark(level="normal", reason=...)``        ``min(current, now + expire_days)``, ``flagged = 0``
``mark(..., skill="<name>")``               sets the skill pointer; the level is whatever ``level`` says
==========================================  =====================================================

Lowering needs a reason of at least ``MIN_REASON_CHARS`` characters and ``MIN_REASON_WORDS`` distinct words:
every ``normal``, and a ``flag`` on a permanent entry (the only other way out of ``permanent``). The reason
goes to ``events.reason`` with the old and the new expiry. A degrade never lengthens a life: a permanent entry
gets 30 days from now, any other keeps its expiry when that is sooner. Nothing here deletes.

Reads filter on ``expires_at IS NULL OR expires_at > now``: an entry past its time is invisible to ``entry``,
``recall`` and ``mark`` (and to ``index.match``) before any sweep, and is never revived.

Nothing here raises and nothing here creates the database: every function answers a small dict whose
``status`` is ``ok``, ``absent``, ``expired``, ``refused`` or ``error`` (an index error, logged at DEBUG).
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

# How long "longer" is: a second recall or a flag keeps an entry at least this many days. A constant, not a setting.
LONG_DAYS = 90
MIN_REASON_CHARS = 20
# ... and at least this many distinct words (case ignored): whitespace or one repeated word is no reason.
MIN_REASON_WORDS = 3
LEVELS = ("flag", "permanent", "normal")
# A skill pointer is a skill name (``plugin:skill`` for a plugin's), never a path.
_SKILL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_:-]{0,63}")
_COLUMNS = ("id, lineage, ref, kind, created_at, expires_at, flagged, recalls, last_recall_at, skill, chars,"
            " summary, tool, archive")


def _now(now: float | None) -> float:
    return time.time() if now is None else float(now)


def _days(expire_days: float | None) -> float:
    return _index.expire_days_value(expire_days) * _index.DAY_SECONDS


def _fetch(connection: sqlite3.Connection, lineage: str, ref: str) -> dict[str, Any] | None:
    connection.row_factory = sqlite3.Row
    row = connection.execute(f"SELECT {_COLUMNS} FROM entries WHERE lineage=? AND ref=?",
                             (lineage, ref)).fetchone()
    return dict(row) if row is not None else None


def _is_live(row: dict[str, Any], now: float) -> bool:
    return row["expires_at"] is None or row["expires_at"] > now


def _life_of(row: dict[str, Any]) -> dict[str, Any]:
    return {"expires_at": row["expires_at"], "flagged": bool(row["flagged"]), "skill": row["skill"]}


def _event(connection: sqlite3.Connection, *, at: float, entry_id: int, session_id: str | None, action: str,
           reason: str | None, detail: dict[str, Any]) -> None:
    connection.execute(
        "INSERT INTO events (at, entry_id, session_id, action, reason, detail) VALUES (?,?,?,?,?,?)",
        (at, entry_id, session_id, action, reason, json.dumps(detail, sort_keys=True)))


def _is_reason(text: str) -> bool:
    """The floor for a degrade reason: long enough, and more than a repeated word. Nothing judges its sense."""
    return len(text) >= MIN_REASON_CHARS and len({word.lower() for word in text.split()}) >= MIN_REASON_WORDS


def _gone(row: dict[str, Any] | None) -> dict[str, Any]:
    if row is None:
        return {"status": "absent"}
    return {"status": "expired", "expires_at": row["expires_at"]}


def entry(base: Path | str, lineage: str, ref: str, now: float | None = None) -> dict[str, Any] | None:
    """The live entry row for ``<lineage>/<ref>``, or None when it is unknown, expired or unreadable."""
    if not _index.index_path(base).exists():
        return None
    try:
        with closing(_index.connect(base)) as connection:
            row = _fetch(connection, lineage, ref)
        return row if row is not None and _is_live(row, _now(now)) else None
    except Exception:
        logger.debug("ctxpkg entry read failed for %s/%s", lineage, ref, exc_info=True)
        return None


def state(base: Path | str, lineage: str, ref: str, now: float | None = None) -> dict[str, Any]:
    """Whether ``<lineage>/<ref>`` is ``live``, ``expired`` (not swept yet), ``absent`` or unreadable (``error``).

    ``live`` and ``expired`` carry ``expires_at``. Reads only; never creates the database.
    """
    if not _index.index_path(base).exists():
        return {"status": "absent"}
    try:
        with closing(_index.connect(base)) as connection:
            row = _fetch(connection, lineage, ref)
        if row is None:
            return {"status": "absent"}
        return {"status": "live" if _is_live(row, _now(now)) else "expired", "expires_at": row["expires_at"]}
    except Exception:
        logger.debug("ctxpkg entry state read failed for %s/%s", lineage, ref, exc_info=True)
        return {"status": "error"}


def recall(base: Path | str, lineage: str, ref: str, *, now: float | None = None,
           expire_days: float | None = None, session_id: str | None = None) -> dict[str, Any]:
    """Count one recall of a live entry and extend its life; writes one ``recall`` event.

    ``ok`` carries ``old_expires_at``, ``expires_at``, ``recalls``, ``flagged`` and ``skill``.
    """
    if not _index.index_path(base).exists():
        return {"status": "absent"}
    try:
        moment = _now(now)
        with closing(_index.connect(base)) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                row = _fetch(connection, lineage, ref)
                if row is None or not _is_live(row, moment):
                    connection.execute("ROLLBACK")
                    return _gone(row)
                old = row["expires_at"]
                recalls = int(row["recalls"]) + 1
                new = old
                if old is not None:
                    span = _days(expire_days) if recalls == 1 else LONG_DAYS * _index.DAY_SECONDS
                    new = max(old, moment + span)
                connection.execute("UPDATE entries SET expires_at=?, recalls=?, last_recall_at=? WHERE id=?",
                                   (new, recalls, moment, row["id"]))
                try:  # the event counts the recall; a failing write of it does not undo the extension
                    _event(connection, at=moment, entry_id=row["id"], session_id=session_id, action="recall",
                           reason=None, detail={"old_expires_at": old, "new_expires_at": new, "recalls": recalls})
                except sqlite3.Error:
                    logger.debug("ctxpkg recall event not written for entry %s", row["id"], exc_info=True)
                connection.execute("COMMIT")
            except BaseException:
                with suppress(sqlite3.Error):
                    connection.execute("ROLLBACK")
                raise
        return {"status": "ok", "old_expires_at": old, "expires_at": new, "recalls": recalls,
                "flagged": bool(row["flagged"]), "skill": row["skill"]}
    except Exception:
        logger.debug("ctxpkg recall bookkeeping failed for %s/%s", lineage, ref, exc_info=True)
        return {"status": "error"}


def mark(base: Path | str, lineage: str, ref: str, level: str, *, reason: Any = None, skill: Any = None,
         now: float | None = None, expire_days: float | None = None,
         session_id: str | None = None) -> dict[str, Any]:
    """Set a live entry's level (``flag``, ``permanent`` or ``normal``) and, when given, its skill pointer.

    ``ok`` carries the entry's ``old`` and ``new`` life (``expires_at``, ``flagged``, ``skill``). A lowering
    without a reason of at least ``MIN_REASON_CHARS`` characters is ``refused`` and changes nothing. One
    event is written: ``flag``, ``permanent``, or ``degrade`` with the reason for a lowering.
    """
    if level not in LEVELS:
        return {"status": "refused", "error": f"level must be one of {', '.join(LEVELS)}"}
    if skill is not None and not (isinstance(skill, str) and _SKILL_RE.fullmatch(skill.strip())):
        return {"status": "refused", "error": "skill must be a skill name (letters, digits, '-', '_', ':')"}
    reason_text = reason.strip() if isinstance(reason, str) else ""
    if not _index.index_path(base).exists():
        return {"status": "absent"}
    try:
        moment = _now(now)
        with closing(_index.connect(base)) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                row = _fetch(connection, lineage, ref)
                if row is None or not _is_live(row, moment):
                    connection.execute("ROLLBACK")
                    return _gone(row)
                old = row["expires_at"]
                lowering = level == "normal" or (level == "flag" and old is None)
                if lowering and not _is_reason(reason_text):
                    connection.execute("ROLLBACK")
                    return {"status": "refused",
                            "error": f"lowering an entry to {level!r} needs a reason of at least "
                                     f"{MIN_REASON_CHARS} characters and {MIN_REASON_WORDS} distinct words "
                                     "saying why it is wrong or superseded"}
                long_from_now = moment + LONG_DAYS * _index.DAY_SECONDS
                if level == "permanent":
                    new, flagged, action = None, int(row["flagged"]), "permanent"
                elif level == "flag":
                    new = long_from_now if old is None else max(old, long_from_now)
                    flagged, action = 1, "degrade" if lowering else "flag"
                else:
                    # A degrade never lengthens a life: the earlier of what it had and 30 days from now.
                    new = moment + _days(expire_days)
                    new = new if old is None else min(old, new)
                    flagged, action = 0, "degrade"
                pointer = skill.strip() if isinstance(skill, str) else row["skill"]
                connection.execute("UPDATE entries SET expires_at=?, flagged=?, skill=? WHERE id=?",
                                   (new, flagged, pointer, row["id"]))
                _event(connection, at=moment, entry_id=row["id"], session_id=session_id, action=action,
                       reason=reason_text if lowering else None,
                       detail={"level": level, "old_expires_at": old, "new_expires_at": new})
                connection.execute("COMMIT")
            except BaseException:
                with suppress(sqlite3.Error):
                    connection.execute("ROLLBACK")
                raise
        return {"status": "ok", "old": _life_of(row),
                "new": {"expires_at": new, "flagged": bool(flagged), "skill": pointer}}
    except Exception:
        logger.debug("ctxpkg mark failed for %s/%s", lineage, ref, exc_info=True)
        return {"status": "error"}
