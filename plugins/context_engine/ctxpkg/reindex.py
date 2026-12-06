"""``/context-store reindex``: give every episode file of a seat a row in ``index.db`` (context store, step 13).

For stores written before the index existed (the per-lineage ``index.jsonl`` is all they have) and for any
episode file a locked index left without a row. A dry run unless ``--apply``.

What a run does, per lineage directory under ``<HERMES_HOME>/ctxpkg``:

* one entry per ``ep-NNNN.md`` file: from its ``index.jsonl`` row when it has one, else from the file itself
  (creation time = the file's, ids from the text);
* kind ``tool`` for a ref in that lineage's ``view.json`` ``stub_calls`` or a row that says so, else ``turn``;
* an empty summary becomes the mechanical line (the turn's opening text and its tool names);
* a new entry expires ``ctxpkg.expire_days`` (30) after THIS run, whatever its age; its creation time stays;
* a ref with a logged recall (``recalls.jsonl``) starts with ``recalls`` = 1;
* what is indexed and embedded is the file's text through the host's redaction (summary, ids, full-text body,
  embedding input); the file itself is left as it is.

What it never does: delete or rewrite a file; touch the life of a row that exists (``created_at``,
``expires_at``, ``flagged``, ``recalls``, ``last_recall_at``, ``skill``), its text columns or its vector. The
one change to an existing row is an empty summary filled in. So a second run changes nothing.

An ``index.jsonl`` row whose file is gone is skipped and counted. A file that cannot be indexed (refused
path, unreadable, not UTF-8, over ``index.MAX_EPISODE_BYTES`` = 20 MB, which is never read) is counted and
named. A lineage directory that is a symlink is refused before anything in it is listed or opened. With ``--apply`` and an embedding model configured the
run ends with ``embed.embed_missing`` over every row; with none, vectors stay empty.
"""

from __future__ import annotations

import json
import logging
import re
import time
from contextlib import closing, suppress
from pathlib import Path
from typing import Any

from . import index as _index
from .episodes import extract_ids, redact_line

logger = logging.getLogger(__name__)

COMMAND = "context-store"
HELP = ("Usage: /context-store reindex [--apply]\n"
        "Gives every episode file of this seat a row in the search index. A dry run unless --apply; "
        "it never deletes a file and never changes the life of an entry that is already indexed.")
EMBED_TIMEOUT_SECONDS = 30.0
EMBED_BUDGET_SECONDS = 900.0
_EPISODE_FILE_RE = re.compile(r"(ep-[0-9]{4})\.md")
_TOOL_CALL_RE = re.compile(r"\[tool_call ([A-Za-z0-9_.:-]+)\(")
# A line that opens the next message of a rendered episode (``episodes._render_message``).
_ROLE_LINE_RE = re.compile(r"(?:user|assistant|tool|system|developer): ?")
_MAX_NAMED = 20


def _json_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return rows
    for line in text.splitlines():
        with suppress(ValueError):
            row = json.loads(line)
            if isinstance(row, dict):
                rows.append(row)
    return rows


def _stub_calls(directory: Path) -> dict[str, str]:
    """``ref -> tool name`` from the lineage's ``view.json`` ``stub_calls`` (``{ref: [name, arguments]}``)."""
    try:
        raw = json.loads((directory / "view.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    calls = raw.get("stub_calls") if isinstance(raw, dict) else None
    out: dict[str, str] = {}
    for ref, entry in (calls.items() if isinstance(calls, dict) else ()):
        name = entry[0] if isinstance(entry, (list, tuple)) and entry else ""
        out[str(ref)] = str(name) if name else ""
    return out


def _logged_recalls(directory: Path) -> dict[str, float]:
    """``ref -> time of its newest logged recall`` from the lineage's ``recalls.jsonl`` (status ``ok``)."""
    out: dict[str, float] = {}
    for row in _json_rows(directory / "recalls.jsonl"):
        ref, at = row.get("ref"), row.get("at")
        if isinstance(ref, str) and row.get("status") == "ok" and isinstance(at, (int, float)):
            out[ref] = max(out.get(ref, 0.0), float(at))
    return out


def mechanical_line(text: str, ref: str) -> str:
    """The summary of an episode that has none, from its stored text: the turn's opening and its tool names."""
    from .compaction import cut_words

    opening = ""
    lines = text.splitlines()
    for number, line in enumerate(lines):
        if line.startswith("user: "):
            block = [line[len("user: "):]]
            for following in lines[number + 1:number + 6]:
                if _ROLE_LINE_RE.match(following):
                    break
                block.append(following)
            opening = " ".join(" ".join(block).split())
            break
    if not opening:
        first = next((line for line in lines if line.strip()), "")
        opening = " ".join(first.split(": ", 1)[-1].split())
    head = opening[:160].strip()
    tools = ", ".join(dict.fromkeys(_TOOL_CALL_RE.findall(text)))
    line = cut_words(f"{head} (tools: {tools})" if head and tools else (f"(tools: {tools})" if tools else head), 400)
    return line or f"{ref} ({len(text):,} characters)"


def _number(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _clean_ids(ids: list[str]) -> list[str]:
    """The ids of an old row, without any the host's redaction would change (an id is kept whole or dropped)."""
    return [value for value in ids if redact_line(value) == value]


def plan(base: Path | str) -> dict[str, Any]:
    """Read the store and say what a run would do; writes nothing and creates nothing."""
    root = Path(base)
    known: dict[tuple[str, str], tuple[int, str]] = {}
    if _index.index_path(root).exists():
        with closing(_index.connect(root)) as connection:
            for entry_id, lineage, ref, summary in connection.execute(
                    "SELECT id, lineage, ref, summary FROM entries"):
                known[(lineage, ref)] = (int(entry_id), summary or "")
    report: dict[str, Any] = {"directories": 0, "with_episodes": 0, "files": 0, "indexed": 0, "new": [],
                              "fill": [], "missing": [], "failed": [], "no_jsonl_row": 0}
    try:
        directories = sorted(item for item in root.iterdir() if item.is_dir())
    except OSError:
        directories = []
    for directory in directories:
        lineage = directory.name
        report["directories"] += 1
        if directory.is_symlink():
            # Refused before anything in it is listed or opened: it may point outside the store.
            report["failed"].append((lineage, "refused path"))
            continue
        try:
            names = sorted(item.name for item in directory.iterdir())
        except OSError as exc:
            report["failed"].append((lineage, type(exc).__name__))
            continue
        files = [found.group(1) for found in map(_EPISODE_FILE_RE.fullmatch, names) if found]
        rows = {row["ref"]: row for row in _json_rows(directory / "index.jsonl") if isinstance(row.get("ref"), str)}
        report["missing"] += [f"{lineage}/{ref}" for ref in sorted(rows) if ref not in files]
        if not files:
            continue
        report["with_episodes"] += 1
        report["files"] += len(files)
        stubs, recalls = _stub_calls(directory), _logged_recalls(directory)
        for ref in files:
            name = f"{lineage}/{ref}"
            path = _index.episode_file(root, lineage, ref)
            if path is None:
                report["failed"].append((name, "refused path"))
                continue
            try:
                size = path.stat().st_size
            except OSError as exc:
                report["failed"].append((name, type(exc).__name__))
                continue
            if size > _index.MAX_EPISODE_BYTES:
                # Never read into memory: counted, named and logged.
                logger.warning("ctxpkg reindex: %s is %d bytes, over the %d-byte cap; not indexed", name, size,
                               _index.MAX_EPISODE_BYTES)
                report["failed"].append((name, f"too large ({size:,} bytes)"))
                continue
            row = rows.get(ref)
            existing = known.get((lineage, ref))
            if existing is not None:
                report["indexed"] += 1
                if not existing[1].strip():
                    report["fill"].append({"id": existing[0], "lineage": lineage, "ref": ref, "path": path})
                continue
            report["no_jsonl_row"] += row is None
            row = row or {}
            tool_row = row.get("kind") == "tool"
            report["new"].append({
                "lineage": lineage, "ref": ref, "path": path, "created_at": _number(row.get("created_at")),
                "summary": row.get("summary") if isinstance(row.get("summary"), str) else "",
                "ids": [str(value) for value in row["ids"]] if isinstance(row.get("ids"), list) else None,
                "kind": "tool" if tool_row or ref in stubs else "turn",
                "tool": (row.get("tool") if tool_row else stubs.get(ref)) or None,
                "archive": row.get("archive") if tool_row and isinstance(row.get("archive"), str) else None,
                "recalled_at": recalls.get(ref),
            })
    return report


def _read(item: dict[str, Any]) -> str:
    """The episode's text as it is INDEXED: the file through the host's redaction. The file is not rewritten,
    so a migrated episode that holds a credential keeps it on disk and ``recall`` returns the file; the
    full-text index, the ids, the summary and the embedding input are made from the redacted text."""
    return redact_line(item["path"].read_text(encoding="utf-8"))


def reindex(base: Path | str, *, apply: bool = False, now: float | None = None,
            expire_days: float | None = None, embed_settings: Any = None) -> dict[str, Any]:
    """Index every episode file under *base* that has no row; a dry run unless *apply*.

    Answers the counts ``render`` prints: ``entries`` (rows the index holds after the run: for a dry run,
    would hold), ``added``, ``indexed`` (already there), ``kinds``, ``filled`` (empty summaries given the
    mechanical line), ``missing`` (index rows without a file), ``failed`` (files not indexed, with why),
    ``changed`` (rows written by this run) and, after an apply, ``embedding``.
    """
    root = Path(base)
    moment = time.time() if now is None else float(now)
    days = _index.expire_days_value(expire_days)
    report = plan(root)
    failed: list[tuple[str, str]] = list(report["failed"])
    kinds = {"turn": 0, "tool": 0}
    added = filled = changed = 0
    locked = False
    for item in report["new"]:
        name = f"{item['lineage']}/{item['ref']}"
        try:
            text = _read(item)
            created_at = item["created_at"] if item["created_at"] is not None else item["path"].stat().st_mtime
        except (OSError, UnicodeDecodeError) as exc:
            failed.append((name, type(exc).__name__))
            continue
        blank = not item["summary"].strip()
        if apply and not locked:
            outcome: dict[str, Any] = {}
            entry_id = _index.add_entry(
                root, lineage=item["lineage"], ref=item["ref"], text=text, kind=item["kind"],
                created_at=created_at, expires_at=moment + days * _index.DAY_SECONDS,
                summary=mechanical_line(text, item["ref"]) if blank else redact_line(item["summary"]),
                ids=_clean_ids(item["ids"]) if item["ids"] is not None else extract_ids(text), tool=item["tool"],
                archive=item["archive"], outcome=outcome)
            if entry_id is None:
                locked = locked or outcome.get("status") == "locked"
                failed.append((name, "index is locked" if outcome.get("status") == "locked" else "index write failed"))
                continue
            if item["recalled_at"] is not None:
                with closing(_index.connect(root)) as connection:
                    connection.execute("UPDATE entries SET recalls=1, last_recall_at=? WHERE id=? AND recalls=0",
                                       (item["recalled_at"], entry_id))
        elif apply:
            failed.append((name, "index is locked"))
            continue
        added += 1
        filled += blank
        changed += bool(apply)
        kinds[item["kind"]] += 1
    for item in report["fill"]:
        name = f"{item['lineage']}/{item['ref']}"
        try:
            text = _read(item)
        except (OSError, UnicodeDecodeError) as exc:
            failed.append((name, type(exc).__name__))
            continue
        if apply and not _fill_summary(root, item["id"], mechanical_line(text, item["ref"]), text):
            failed.append((name, "index write failed"))
            continue
        filled += 1
        changed += bool(apply)
    answer: dict[str, Any] = {
        "applied": bool(apply), "directories": report["directories"], "with_episodes": report["with_episodes"],
        "files": report["files"], "indexed": report["indexed"], "added": added, "kinds": kinds,
        "entries": report["indexed"] + added, "filled": filled, "missing": report["missing"], "failed": failed,
        "no_jsonl_row": report["no_jsonl_row"], "changed": changed,
    }
    if apply:
        answer["embedding"] = _embed(root, embed_settings)
    return answer


def _fill_summary(root: Path, entry_id: int, summary: str, text: str) -> bool:
    """Give an existing row with an empty summary the mechanical line; nothing else of the row changes."""
    try:
        with closing(_index.connect(root)) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                row = connection.execute("SELECT ids FROM entries WHERE id=? AND trim(summary)=''",
                                         (entry_id,)).fetchone()
                if row is not None:
                    try:
                        ids = json.loads(row[0] or "[]")
                    except ValueError:
                        ids = []
                    connection.execute("UPDATE entries SET summary=? WHERE id=?", (summary, entry_id))
                    connection.execute("DELETE FROM entries_fts WHERE rowid=?", (entry_id,))
                    connection.execute("INSERT INTO entries_fts (rowid, summary, ids, body) VALUES (?,?,?,?)",
                                       (entry_id, summary, " ".join(str(value) for value in ids), text))
                connection.execute("COMMIT")
            except BaseException:
                with suppress(Exception):
                    connection.execute("ROLLBACK")
                raise
        return True
    except Exception:
        logger.debug("ctxpkg reindex could not fill the summary of entry %s", entry_id, exc_info=True)
        return False


def _embed(root: Path, settings: Any) -> dict[str, Any]:
    """Vectors for every row that has none, when a model is configured; ``{"status": "off"}`` otherwise."""
    from . import embed as _embed_module

    if settings is None or not getattr(settings, "enabled", False):
        return {"status": "off", "embedded": 0}
    # A row marked ``<model>#failed-n`` and still without a vector is tried again: a reindex by hand is the
    # way back for a row an earlier pass gave up on.
    try:
        with closing(_index.connect(root)) as connection:
            connection.execute("UPDATE entries SET embed_model=NULL WHERE embed_model LIKE ? AND vector IS NULL",
                               (f"%{_embed_module.FAILED_MARK}%",))
    except Exception:
        logger.debug("ctxpkg reindex could not clear the failure marks", exc_info=True)
    return _embed_module.embed_missing(root, settings, limit=1_000_000, timeout=EMBED_TIMEOUT_SECONDS,
                                       budget=EMBED_BUDGET_SECONDS)


def _named(items: list[str]) -> str:
    shown = ", ".join(items[:_MAX_NAMED])
    return shown + (f", and {len(items) - _MAX_NAMED} more" if len(items) > _MAX_NAMED else "")


def render(answer: dict[str, Any]) -> str:
    """The command's reply. Its first line ends in ``<N> entries``."""
    applied = answer["applied"]
    kinds = answer["kinds"]
    lines = [
        f"ctxpkg reindex ({'applied' if applied else 'dry run, nothing written'}): {answer['entries']} entries",
        f"  lineage directories: {answer['directories']} ({answer['with_episodes']} hold episode files); "
        f"episode files: {answer['files']}",
        f"  already indexed: {answer['indexed']}",
        f"  {'added' if applied else 'to add'}: {answer['added']} (turn {kinds['turn']}, tool {kinds['tool']}; "
        f"{answer['no_jsonl_row']} had no index.jsonl row)",
        f"  empty summaries {'given' if applied else 'to give'} the mechanical line: {answer['filled']}",
        f"  index.jsonl rows without a file (skipped): {len(answer['missing'])}"
        + (f": {_named(answer['missing'])}" if answer["missing"] else ""),
        f"  files that could not be indexed: {len(answer['failed'])}"
        + (": " + _named([f"{name} ({why})" for name, why in answer["failed"]]) if answer["failed"] else ""),
    ]
    if applied:
        embedding = answer.get("embedding") or {}
        if embedding.get("status") == "off":
            lines.append("  vectors: none made (no ctxpkg.embed.model is set); search is by keyword")
        else:
            lines.append(f"  vectors made: {embedding.get('embedded', 0)}"
                         + (f" (stopped: {embedding.get('error')})" if embedding.get("failed") else "")
                         + (" (time budget spent; run again for the rest)" if embedding.get("budget_spent") else ""))
        lines.append(f"  rows written by this run: {answer['changed']}")
    else:
        lines.append("  run `/context-store reindex --apply` to write")
    return "\n".join(lines)


def handle(raw_args: str = "") -> str:
    """The ``/context-store`` slash command."""
    words = (raw_args or "").split()
    if not words or words[0] != "reindex" or [word for word in words[1:] if word != "--apply"]:
        return HELP
    try:
        from . import store as store_module
        from .compaction import load_settings

        settings = load_settings()
        base = store_module.get_hermes_home() / "ctxpkg"
        return render(reindex(base, apply="--apply" in words[1:], expire_days=settings.expire_days,
                              embed_settings=settings.embed))
    except Exception as exc:
        logger.debug("ctxpkg reindex failed", exc_info=True)
        return f"ctxpkg reindex failed: {type(exc).__name__}: {str(exc)[:200]}"
