"""The three ``ctxpkg`` tools: ``context_search``, ``recall`` and ``context_mark``.

A ref is ``ep-NNNN`` (the running session's own lineage) or ``<lineage>/ep-NNNN`` as a search returns it.
It is validated with one regular expression before any path is built, and a seat-wide ref is then held to
``index.episode_file``: the file must resolve to exactly ``<home>/ctxpkg/<lineage>/<ref>.md``.

Every function returns a plain dict for the engine to serialise, and none raises for bad input.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import index as _index
from . import life as _life
from . import search as _search
from . import sweep as _sweep
from .embed import EmbedSettings
from .store import MAX_PART_CHARS, EpisodeStore, split_parts

SEARCH_DEFAULT_LIMIT = 5
SEARCH_MAX_LIMIT = 10
SUMMARY_CHARS = 200
# ep-NNNN, or one plain path component and a slash before it. ``[0-9]``: ``\\d`` also matches non-ASCII digits.
# An error never echoes more of its input than this many characters.
ECHO_CHARS = 200
_REF_RE = re.compile(r"(?:([A-Za-z0-9_.-]+)/)?(ep-[0-9]{4})")

SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "context_search",
        "description": (
            "Search this seat's context store: every episode and tool output offloaded from any session, by "
            "keyword and by meaning. Returns a short list (ref, date, kind, life, summary), never the text; "
            "read one with recall. Use it before redoing work or asking again for something already seen."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look for: words, a path, an id, a question."},
                "limit": {"type": "integer", "description": "How many rows; default 5.", "minimum": 1,
                          "maximum": SEARCH_MAX_LIMIT},
            },
            "required": ["query"],
        },
    },
    {
        "name": "recall",
        "description": (
            "Read a stored episode back in full. The context lists this session's episodes as `ep-<NNNN> · "
            "turns a-b · k chars · summary · ids: ...`; context_search returns refs of the form "
            "`<lineage>/ep-<NNNN>` from any session. Text comes back in parts of at most 24000 chars, split on "
            "line boundaries. A recall keeps the entry longer (30 days, 90 from the second recall) and keeps a "
            "session's own episode warm for a few turns."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "ref": {"type": "string", "description": "ep-<four digits> for this session (e.g. ep-0007), or "
                                                         "<lineage>/ep-<four digits> as context_search gives it."},
                "part": {"type": "integer", "description": "1-based part number; default 1.", "minimum": 1},
            },
            "required": ["ref"],
        },
    },
    {
        "name": "context_mark",
        "description": (
            "Set how long a stored entry is kept. `flag`: at least 90 days from now. `permanent`: no expiry. "
            "`normal`: back to 30 days from now. Lowering an entry (`normal`, or `flag` on a permanent one) "
            "needs `reason`: at least 20 characters saying why it is wrong or superseded. Nothing is deleted "
            "on request. `skill` records the skill the content was moved into. Returns the old and new life."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "ref": {"type": "string", "description": "ep-<four digits>, or <lineage>/ep-<four digits>."},
                "level": {"type": "string", "enum": list(_life.LEVELS)},
                "reason": {"type": "string", "description": "Required when the level goes down."},
                "skill": {"type": "string", "description": "Optional skill name the content now lives in."},
            },
            "required": ["ref", "level"],
        },
    },
]


def parse_ref(ref: Any) -> tuple[str | None, str] | None:
    """``(lineage or None, ep-NNNN)`` for a well-formed ref, else None. Builds no path."""
    if not isinstance(ref, str):
        return None
    found = _REF_RE.fullmatch(ref)
    if found is None or found.group(1) in (".", ".."):
        return None
    return found.group(1), found.group(2)


def date_text(epoch: Any) -> str:
    """*epoch* as a UTC ``YYYY-MM-DD``."""
    try:
        return datetime.fromtimestamp(float(epoch), tz=UTC).strftime("%Y-%m-%d")
    except (TypeError, ValueError, OverflowError, OSError):
        return "?"


def life_text(expires_at: Any, flagged: Any) -> str:
    """An entry's life in words: ``expires <date>``, ``permanent``, with ``flagged`` in front when it is."""
    tail = "permanent" if expires_at is None else f"expires {date_text(expires_at)}"
    return f"flagged, {tail}" if flagged else tail


def shown(value: Any) -> Any:
    """*value* as an error may echo it: a string cut to ``ECHO_CHARS``, anything else as its cut ``repr``."""
    if isinstance(value, str):
        return value if len(value) <= ECHO_CHARS else value[:ECHO_CHARS] + "..."
    if value is None or isinstance(value, (bool, int, float)):
        return value
    text = repr(value)
    return text if len(text) <= ECHO_CHARS else text[:ECHO_CHARS] + "..."


def bad_ref(ref: Any) -> dict[str, Any]:
    return {"error": "ref must be 'ep-' and four digits, or '<lineage>/ep-' and four digits as context_search "
                     f"returns it, got {shown(ref)!r}"}


def _expired(name: Any, expires_at: Any) -> dict[str, Any]:
    return {"error": f"{name} expired on {date_text(expires_at)}"}


def context_search(base: Path | str, args: dict[str, Any], *, settings: EmbedSettings | None,
                   now: float) -> dict[str, Any]:
    """``{"mode", "results"}``: at most ``limit`` rows, no entry text. A search is not a use: nothing is written."""
    query = args.get("query")
    if not isinstance(query, str) or not query.strip():
        return {"error": "query must be a non-empty string"}
    raw = args.get("limit")
    limit = SEARCH_DEFAULT_LIMIT
    if isinstance(raw, int) and not isinstance(raw, bool):
        limit = max(1, min(SEARCH_MAX_LIMIT, raw))
    answer = _search.search(base, query, limit=limit, settings=settings, now=now)
    rows = []
    for row in answer["results"][:limit]:
        shown = {
            "ref": f"{row['lineage']}/{row['ref']}",
            "date": date_text(row["created_at"]),
            "kind": row["kind"],
            "life": life_text(row["expires_at"], row["flagged"]),
            "summary": (row["summary"] or "")[:SUMMARY_CHARS],
        }
        if row.get("tool"):
            shown["tool"] = row["tool"]
        if row.get("skill"):
            shown["skill"] = row["skill"]
        rows.append(shown)
    return {"mode": answer["mode"], "results": rows}


def _target(store: EpisodeStore, lineage: str | None, ref: str) -> EpisodeStore | None:
    """The store that holds ``<lineage>/<ref>``: the session's own for a bare ref, None when it is refused."""
    if lineage is None or lineage == store.root.name:
        return store
    path = _index.episode_file(store.root.parent, lineage, ref)
    return EpisodeStore(path.parent) if path is not None else None


def _read_only_life(base: Path, lineage: str, ref: str, now: float) -> dict[str, Any]:
    """The outcome ``life.recall`` would give, without counting the recall or moving the expiry."""
    row = _life.entry(base, lineage, ref, now=now)
    if row is not None:
        return {"status": "ok", "expires_at": row["expires_at"], "flagged": bool(row["flagged"]),
                "skill": row["skill"]}
    return _life.state(base, lineage, ref, now=now)


def recall(store: EpisodeStore, args: dict[str, Any], *, now: float, expire_days: float | None,
           session_id: str | None, extend: bool = True) -> dict[str, Any]:
    """One part of an episode's text, with the entry's new life: a recall extends it.

    Reading the parts of one entry is ONE recall: only a call for part 1 counts and extends the life. A call
    for a later part returns its text and the current life and writes nothing.

    With *extend* false (a machine-paced session) the text and the current life come back and nothing is
    written: no recall is counted, no expiry moves, no warmth is renewed.
    """
    name = args.get("ref")
    parsed = parse_ref(name)
    if parsed is None:
        return bad_ref(name)
    lineage, ref = parsed
    name = shown(name)
    raw_part = args.get("part")
    try:
        # An absent part is 1; an explicit 0 is not silently promoted, it is out of the 1-based range.
        part = 1 if raw_part is None else int(raw_part)
    except (TypeError, ValueError):
        return {"error": "part must be a positive integer", "ref": name}
    if part < 1:
        return {"error": "part must be a positive integer", "ref": name}
    target = _target(store, lineage, ref)
    if target is None:
        return {"error": f"{name} is not an episode of this store"}
    base, owner = store.root.parent, target.root.name
    text = target.read(ref)
    if text is None:
        state = _life.state(base, owner, ref, now=now)
        gone = state if state["status"] == "expired" else _sweep.expired(base, owner, ref)
        if gone:
            return _expired(name, gone.get("expires_at"))
        answer: dict[str, Any] = {"error": f"unknown episode ref {name}"}
        if lineage is None:
            answer["known"] = store.nearest(ref, limit=10)
        return answer
    parts = split_parts(text, MAX_PART_CHARS)
    if part > len(parts):
        return {"error": f"{name} has {len(parts)} part(s), not {part}", "ref": name, "parts": len(parts)}
    extend = extend and part == 1
    if extend:
        outcome = _life.recall(base, owner, ref, now=now, expire_days=expire_days, session_id=session_id)
    else:
        outcome = _read_only_life(base, owner, ref, now)
    if outcome["status"] == "expired":
        return _expired(name, outcome.get("expires_at"))
    if extend and target is store:
        store.renew(ref)
    answer = {"ref": name, "part": part, "parts": len(parts), "text": parts[part - 1]}
    if outcome["status"] == "ok":
        answer["life"] = life_text(outcome["expires_at"], outcome["flagged"])
        if outcome.get("skill"):
            answer["skill"] = outcome["skill"]
    return answer


def _life_shown(life: dict[str, Any]) -> dict[str, Any]:
    shown = {"life": life_text(life["expires_at"], life["flagged"]), "expires_at": life["expires_at"]}
    if life.get("skill"):
        shown["skill"] = life["skill"]
    return shown


def context_mark(store: EpisodeStore, args: dict[str, Any], *, now: float, expire_days: float | None,
                 session_id: str | None) -> dict[str, Any]:
    """Set an entry's level and, when given, its skill pointer; returns its old and new life."""
    name = args.get("ref")
    parsed = parse_ref(name)
    if parsed is None:
        return bad_ref(name)
    lineage, ref = parsed
    name = shown(name)
    level = args.get("level")
    if level not in _life.LEVELS:
        return {"error": f"level must be one of {', '.join(_life.LEVELS)}"}
    target = _target(store, lineage, ref)
    if target is None:
        return {"error": f"{name} is not an episode of this store"}
    outcome = _life.mark(store.root.parent, target.root.name, ref, level, reason=args.get("reason"),
                         skill=args.get("skill"), now=now, expire_days=expire_days, session_id=session_id)
    status = outcome["status"]
    if status == "ok":
        return {"ref": name, "level": level, "old": _life_shown(outcome["old"]), "new": _life_shown(outcome["new"])}
    if status == "expired":
        return _expired(name, outcome.get("expires_at"))
    if status == "absent":
        return {"error": f"unknown episode ref {name}"}
    if status == "refused":
        return {"error": outcome.get("error") or "refused"}
    return {"error": "the context store's index is not available"}
