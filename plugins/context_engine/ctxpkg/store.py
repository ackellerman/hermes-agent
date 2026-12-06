"""The ``ctxpkg`` episode store: one file per episode, an index, and the warmth ledger.

Layout, under ``<HERMES_HOME>/ctxpkg/<compression-lineage root>/`` (mode 0700):

* ``ep-<NNNN>.md`` — the rendered episode, mode 0600, written atomically (temp file then ``os.replace``), so a
  crash mid-write leaves the previous file intact;
* ``index.jsonl`` — one JSON object per episode: ``ref, created_at, turn_first, turn_last, chars, ids, summary``;
* ``blocks.jsonl`` — one JSON string per reference block, the exact ``user`` text each compaction emitted, so
  ``on_session_start`` can re-register them as cache anchors in a fresh process;
* ``warm.json`` — the turn counter and each ref's last-use turn; ``recall`` and a mention in the assistant text of
  a finished turn renew it.

Beside the lineage directories, ``<HERMES_HOME>/ctxpkg/index.db`` is the seat's index (``index.py``): every
``write_episode`` of every lineage adds one entry row and one full-text row there. It is fail-open: an index
error is logged at DEBUG and the episode is written all the same.

The lineage root is the same walk ``agent/prompt_cache_scope.py`` uses, so a compaction that rotates the physical
session id keeps writing to one store. It is that walk only: a ``--source tool`` rotation root
(``prompt_cache_scope.conversation_id`` follows it) is not followed here, so a tool-source gateway that rotates
sessions forks the store at each rotation. Nothing writes a store across processes, so one in-process lock
serialises the ``warm.json`` read-modify-write between ``recall``'s tool thread and ``on_turn_complete``.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import Any, Iterable

from hermes_constants import get_hermes_home

_logger = logging.getLogger(__name__)
# A ref is exactly ep-<four ASCII digits>; ``[0-9]`` because ``\d`` also matches non-ASCII digits.
RECALL_REF_RE = re.compile(r"ep-[0-9]{4}")
# A session id becomes one path component under ``<home>/ctxpkg/``: only these characters, and never "." or "..".
_SAFE_SESSION_RE = re.compile(r"[A-Za-z0-9_.-]+")
_UNSAFE_SESSION_FALLBACK = "nosession"
MAX_PART_CHARS = 24_000
_DIR_MODE = 0o700
_FILE_MODE = 0o600
_INDEX_NAME = "index.jsonl"
_WARM_NAME = "warm.json"
_BLOCKS_NAME = "blocks.jsonl"
# One engine per process writes a store; this lock keeps a recall (tool thread) and a finished turn from losing
# each other's ``warm.json`` update. It is not a cross-process lock.
_WARM_LOCK = threading.Lock()
# Highest ref number this process has handed out, per store root. ``take_refs`` reserves numbers before the
# text that needs them exists (a compaction names its refs in the summariser's prompt), so plain allocation
# starts above this too: a second writer in the same process, e.g. the retry a host timeout starts while the
# first attempt is still inside its flash call, is never handed a reserved ref.
_REF_RESERVATIONS: dict[str, int] = {}


def atomic_write_text(path: Path, text: str) -> None:
    """Write *text* to *path* through a temp file in the same directory and ``os.replace``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = None
    temp_name = ""
    try:
        descriptor, temp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
        handle = os.fdopen(descriptor, "wb")
        handle.write(text.encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()
        handle = None
        os.chmod(temp_name, _FILE_MODE)
        os.replace(temp_name, path)
        temp_name = ""
    except BaseException:
        if handle is not None:
            with suppress(OSError):
                handle.close()
        if temp_name:
            with suppress(OSError):
                os.unlink(temp_name)
        raise


def split_parts(text: str, limit: int = MAX_PART_CHARS) -> list[str]:
    """Split *text* into <= *limit*-char parts on line boundaries (a single longer line is hard-split)."""
    if limit <= 0:
        return [text]
    parts: list[str] = []
    current: list[str] = []
    size = 0
    for line in text.splitlines(keepends=True):
        while len(line) > limit:
            if current:
                parts.append("".join(current))
                current, size = [], 0
            parts.append(line[:limit])
            line = line[limit:]
        if current and size + len(line) > limit:
            parts.append("".join(current))
            current, size = [], 0
        current.append(line)
        size += len(line)
    if current:
        parts.append("".join(current))
    return parts or [""]

# How long a locked ``index.db`` is remembered: for this long no index write, sweep or embedding pass waits
# for it again.
INDEX_LOCK_MEMORY_SECONDS = 60.0


def _monotonic() -> float:
    return time.monotonic()


class EpisodeStore:
    """The on-disk episode store for one compression lineage."""

    def __init__(self, root: Path):
        self.root = Path(root)
        # ``ctxpkg.expire_days`` for the entries this store indexes; None is the index's default (30).
        self.expire_days: float | None = None
        # The session whose writes this store takes: it is the ``session_id`` of each entry's ``offload``
        # event (``index.add_entry``). The engine sets it; a store with none writes no event.
        self.session_id: str | None = None
        # When an index write last ran into a locked database (``{"until": monotonic seconds}``). While it
        # holds, writes skip the index instead of waiting the timeout again. The engine hands every store
        # it resolves the same dict, so the memory outlives one store object; a store alone keeps its own.
        self._lock_memory: dict[str, float] = {"until": 0.0}

    @property
    def _index_locked(self) -> bool:
        return self._lock_memory.get("until", 0.0) > _monotonic()

    @_index_locked.setter
    def _index_locked(self, value: bool) -> None:
        self._lock_memory["until"] = _monotonic() + INDEX_LOCK_MEMORY_SECONDS if value else 0.0

    def _note_index_locked(self) -> None:
        """Remember for ``INDEX_LOCK_MEMORY_SECONDS`` that the index was locked."""
        self._index_locked = True

    @classmethod
    def for_session(cls, session_id: str | None, session_db: Any = None) -> EpisodeStore:
        """The store for *session_id*'s compression lineage (its root, or the id itself with no lineage)."""
        from agent.prompt_cache_scope import _lineage_root

        physical = str(session_id or "")
        root_id = _lineage_root(physical, session_db) or physical or ""
        if not _SAFE_SESSION_RE.fullmatch(root_id) or root_id in (".", ".."):
            # An id becomes one path component: anything else (a separator, "..", an empty id) would resolve
            # outside ``<home>/ctxpkg/``, so it lands on one fixed safe name instead.
            root_id = _UNSAFE_SESSION_FALLBACK
        return cls(Path(get_hermes_home()) / "ctxpkg" / root_id)

    # ── layout ──────────────────────────────────────────────────────────────

    def ensure(self) -> None:
        """Create ``<home>/ctxpkg`` and this store's directory, both 0700 (the parent lists the session ids)."""
        base = self.root.parent
        base.mkdir(parents=True, exist_ok=True)
        with suppress(OSError):
            os.chmod(base, _DIR_MODE)
        self.root.mkdir(parents=True, exist_ok=True, mode=_DIR_MODE)
        with suppress(OSError):
            os.chmod(self.root, _DIR_MODE)

    def _episode_path(self, ref: str) -> Path:
        return self.root / f"{ref}.md"

    def refs(self) -> list[str]:
        """Every stored ref, ascending."""
        try:
            names = [entry.name for entry in self.root.iterdir()]
        except OSError:
            return []
        found = [name[:-3] for name in names
                 if name.endswith(".md") and RECALL_REF_RE.fullmatch(name[:-3])]
        return sorted(found)

    def next_ref(self) -> str:
        """``ep-<highest existing number + 1>``, zero-padded to four digits.

        Reads only: a number this returns is not reserved, so asking twice gives the same answer. A
        writer that must hold its numbers across a slow call reserves them with ``take_refs``.
        """
        with _WARM_LOCK:
            return f"ep-{self._next_number_locked():04d}"

    def _next_number_locked(self) -> int:
        """One above the highest stored episode, the highest indexed one and the highest ref reserved here.

        Caller holds ``_WARM_LOCK``: reading the directory and the reservation table must be one step, or
        two writers can each see the same highest number.
        """
        highest = _REF_RESERVATIONS.get(str(self.root), 0)
        # ``index.jsonl`` too: the sweep removes an expired episode's file and leaves its row here, and a
        # number that a reference block in some prompt still names must never be handed out again.
        indexed = [row.get("ref") for row in self.index()]
        for ref in [*self.refs(), *(ref for ref in indexed if isinstance(ref, str)
                                    and RECALL_REF_RE.fullmatch(ref))]:
            with suppress(ValueError):
                highest = max(highest, int(ref.rsplit("-", 1)[1]))
        return highest + 1

    def exists(self, ref: str) -> bool:
        """True when *ref* names a regular episode file here (a symlink planted in the dir is not one)."""
        if not RECALL_REF_RE.fullmatch(ref or ""):
            return False
        path = self._episode_path(ref)
        return not path.is_symlink() and path.is_file()

    def nearest(self, ref: str, limit: int = 10) -> list[str]:
        """Up to *limit* stored refs nearest *ref* by number, nearest first."""
        if not RECALL_REF_RE.fullmatch(ref or ""):
            return []
        target = int(ref.rsplit("-", 1)[1])
        known = self.refs()
        known.sort(key=lambda candidate: (abs(int(candidate.rsplit("-", 1)[1]) - target),
                                          int(candidate.rsplit("-", 1)[1])))
        return known[:limit]

    # ── episodes ────────────────────────────────────────────────────────────

    def write_episode(self, text: str, *, turn_first: int, turn_last: int, ids: Iterable[str] = (),
                      summary: str = "", created_at: float | None = None, ref: str | None = None,
                      kind: str = "turn", tool: str | None = None, archive: str | None = None,
                      sha: str | None = None) -> str:
        """Write one episode (atomically) and append its index row; returns its ref.

        ``kind="tool"`` is the copy of one tool result (``offload.py``): its row also carries ``kind``,
        ``tool`` and ``archive`` (the path the host's stub names), ``sha`` when given (the content hash the
        cold-prune copy compares), and it takes no part in turn numbering.

        The summary passes the host's redaction here whoever the caller is (``episodes.redact_line``).

        Allocation, the existence check and the write are one step under the store's in-process lock, so
        two writers in one process (a compaction and a recall) cannot take the same ref. A ``ref`` handed
        in, as ``take_refs`` hands one, is refused when it already names a file: the previous round's
        silent overwrite lost an episode when two compactions took the same ref. Cross-process writers are
        out of scope: nothing but one gateway writes a store.
        """
        from .episodes import redact_line

        summary = redact_line(summary)
        self.ensure()
        with _WARM_LOCK:
            if ref is None:
                ref = f"ep-{self._next_number_locked():04d}"
            elif self.exists(ref):
                raise FileExistsError(f"ctxpkg store already holds {ref}; refusing to overwrite it")
            atomic_write_text(self._episode_path(ref), text)
            row = {
                "ref": ref,
                "created_at": time.time() if created_at is None else float(created_at),
                "turn_first": int(turn_first),
                "turn_last": int(turn_last),
                "chars": len(text),
                "ids": list(ids),
                "summary": summary,
            }
            if kind != "turn":
                row.update({"kind": kind, "tool": tool, "archive": archive})
                if sha:
                    row["sha"] = sha
            self._append_index(row)
        # Outside the lock: the seat index has its own (SQLite) locking and a 5-second busy timeout.
        self._index_entry(row, text)
        return ref

    def _index_entry(self, row: dict[str, Any], text: str) -> None:
        """Insert the episode into the seat index ``<home>/ctxpkg/index.db``; never raises.

        ``index.add_entry`` already swallows and logs its own errors; the guard here also covers a failing
        import, so writing an episode never depends on the index.

        A locked database costs its busy timeout once in ``INDEX_LOCK_MEMORY_SECONDS``: that write logs one
        WARNING and the later ones are skipped (DEBUG). Their rows are missing until a reindex; the episode files are whole.
        """
        try:
            from . import index as _index

            if self._index_locked:
                _logger.debug("ctxpkg index skipped for %s/%s: it was locked a moment ago",
                              self.root.name, row.get("ref"))
                return
            outcome: dict[str, Any] = {}
            _index.add_entry(self.root.parent, lineage=self.root.name, ref=row["ref"], text=text,
                             created_at=row["created_at"], expire_days=self.expire_days,
                             summary=row["summary"], ids=row["ids"], kind=row.get("kind", "turn"),
                             tool=row.get("tool"), archive=row.get("archive"), outcome=outcome,
                             offload_event=bool(self.session_id), session_id=self.session_id)
            if outcome.get("status") == "locked":
                self._note_index_locked()
                _logger.warning(
                    "ctxpkg index.db is locked: %s/%s was written but not indexed, and the index is skipped "
                    "for the next %d seconds", self.root.name, row.get("ref"), int(INDEX_LOCK_MEMORY_SECONDS))
        except Exception:
            _logger.debug("ctxpkg index hook failed for %s/%s", self.root.name, row.get("ref"), exc_info=True)

    def take_refs(self, count: int) -> list[str]:
        """*count* consecutive free refs, reserved under the same lock ``write_episode`` holds.

        A caller that needs refs before the text exists (a compaction names them in the summary prompt)
        reserves them here and passes each back as ``write_episode(..., ref=...)``. The reservation is a
        high-water mark this process keeps per store (``_REF_RESERVATIONS``), so a second ``take_refs``
        and every plain write start above it: two compactions in flight at once, which a host timeout and
        retry produces, never take the same refs. Cross-process reservation stays out of scope, as it does
        for the lock itself.
        """
        if count <= 0:
            return []
        with _WARM_LOCK:
            start = self._next_number_locked()
            _REF_RESERVATIONS[str(self.root)] = start + count - 1
            return [f"ep-{number:04d}" for number in range(start, start + count)]

    def episode_row(self, ref: str) -> dict[str, Any] | None:
        """The index row for *ref*, newest first (a ref can be indexed twice only after a crash)."""
        if not RECALL_REF_RE.fullmatch(ref or ""):
            return None
        for row in reversed(self.index()):
            if row.get("ref") == ref:
                return row
        return None

    def summary_of(self, ref: str) -> str:
        """The stored summary for *ref*, or ``""`` when the ref is unknown or unsummarised."""
        row = self.episode_row(ref) or {}
        summary = row.get("summary")
        return summary if isinstance(summary, str) else ""

    # ── reference blocks ────────────────────────────────────────────────────

    def append_block(self, text: str) -> None:
        """Record one reference block's exact text, in ``blocks.jsonl`` (one JSON string per line).

        ``on_session_start`` replays this file into the anchor registry, so a restarted process keeps
        marking the newest block instead of rewriting the whole prefix.
        """
        if not text:
            return
        self.ensure()
        line = (json.dumps(text, ensure_ascii=False) + "\n").encode("utf-8")
        with _WARM_LOCK:
            descriptor = os.open(str(self.root / _BLOCKS_NAME),
                                 os.O_CREAT | os.O_WRONLY | os.O_APPEND, _FILE_MODE)
            try:
                os.write(descriptor, line)
            finally:
                os.close(descriptor)

    def blocks(self) -> list[str]:
        """Every recorded block text, in the order compactions emitted them (a bad line is skipped)."""
        try:
            text = (self.root / _BLOCKS_NAME).read_text(encoding="utf-8")
        except OSError:
            return []
        found: list[str] = []
        for line in text.splitlines():
            with suppress(ValueError):
                value = json.loads(line)
                if isinstance(value, str) and value:
                    found.append(value)
        return found

    def _append_index(self, row: dict[str, Any]) -> None:
        line = (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        descriptor = os.open(str(self.root / _INDEX_NAME),
                             os.O_CREAT | os.O_WRONLY | os.O_APPEND, _FILE_MODE)
        try:
            os.write(descriptor, line)
        finally:
            os.close(descriptor)

    def index(self) -> list[dict[str, Any]]:
        """Every index row, in write order (a malformed line is skipped, not fatal)."""
        rows: list[dict[str, Any]] = []
        try:
            text = (self.root / _INDEX_NAME).read_text(encoding="utf-8")
        except OSError:
            return rows
        for line in text.splitlines():
            with suppress(ValueError):
                row = json.loads(line)
                if isinstance(row, dict):
                    rows.append(row)
        return rows

    def next_turn(self) -> int:
        """The turn number to continue from: the last indexed episode's ``turn_last`` + 1 (1 when empty).

        Survives a restart and a lineage rotation because it comes from the store, not from a per-span count.
        A ``tool`` row (the copy of one tool result) belongs to no turn and is passed over.
        """
        for row in reversed(self.index()):
            if row.get("kind", "turn") != "turn":
                continue
            turn_last = row.get("turn_last")
            if isinstance(turn_last, int) and not isinstance(turn_last, bool):
                return int(turn_last) + 1
        return 1

    def read(self, ref: str) -> str | None:
        """An episode's text, or None when the ref is unknown (a bad ref never builds a path)."""
        if not RECALL_REF_RE.fullmatch(ref or ""):
            return None
        try:
            # O_NOFOLLOW: a symlink planted in the store dir is refused, never followed out of it.
            descriptor = os.open(str(self._episode_path(ref)), os.O_RDONLY | os.O_NOFOLLOW)
        except OSError:
            return None
        with os.fdopen(descriptor, "rb") as handle:
            return handle.read().decode("utf-8")

    # ── warmth ──────────────────────────────────────────────────────────────

    def _load_warm(self) -> dict[str, Any]:
        try:
            raw = json.loads((self.root / _WARM_NAME).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw = {}
        state = raw if isinstance(raw, dict) else {}
        last_use = state.get("last_use")
        turn = state.get("turn")
        return {
            "turn": int(turn) if isinstance(turn, int) else 0,
            "last_use": {ref: int(value) for ref, value in (last_use or {}).items()
                         if isinstance(value, int) and RECALL_REF_RE.fullmatch(str(ref))}
            if isinstance(last_use, dict) else {},
        }

    def _save_warm(self, state: dict[str, Any]) -> None:
        self.ensure()
        atomic_write_text(self.root / _WARM_NAME, json.dumps(state, sort_keys=True) + "\n")

    def current_turn(self) -> int:
        return self._load_warm()["turn"]

    def bump_turn(self) -> int:
        """Advance the persisted turn counter (the engine's clock for warmth) and return it."""
        with _WARM_LOCK:
            state = self._load_warm()
            state["turn"] += 1
            self._save_warm(state)
            return state["turn"]

    def last_use(self, ref: str) -> int | None:
        return self._load_warm()["last_use"].get(ref)

    def renew(self, ref: str, turn: int | None = None) -> None:
        """Mark *ref* used now (or at *turn*): its warmth window restarts from there."""
        if not RECALL_REF_RE.fullmatch(ref or ""):
            return
        with _WARM_LOCK:
            state = self._load_warm()
            state["last_use"][ref] = state["turn"] if turn is None else int(turn)
            self._save_warm(state)
