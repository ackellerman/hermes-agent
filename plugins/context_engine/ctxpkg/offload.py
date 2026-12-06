"""Tool output into the store on the cold prune (context store, step 12).

The host's prune shortens old tool results, writes each original to ``cache/pruned/`` and names that file in
the stub. This module copies those originals into the episode store as ``tool`` entries so ``context_search``
finds them and ``recall`` reads them. It writes no stub and changes no row: it compares the list the host was
given with the list the host returned, through the two public names of ``tools.tool_result_storage``
(``ARCHIVE_POINTER_SEP`` and ``has_archive_pointer``).

A copy is the original through the host's strict redaction (``agent.redact.redact_derived_text``), as an
episode is (step 11). It expires and is swept like any entry; the ``cache/pruned`` file is the host's and
ages out on the host's own clock.
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Any

from .episodes import extract_ids

logger = logging.getLogger(__name__)

# The floor of the cold pass: a tool result longer than this is shortened on an expired cache. A constant
# (the host's default, and the fleet's setting, is 8,000 for both of its passes).
COLD_PRUNE_MIN_RESULT_CHARS = 2_000
ARGUMENT_HEAD_CHARS = 120
FIRST_LINE_CHARS = 120
# How the host's dedup pass words the row it replaced with a back-reference to a newer identical output.
DUPLICATE_STUB_PREFIX = "[Duplicate tool output"
_POINTER_PATH_RE = re.compile(r"(\S+)")


def _field(call: Any, name: str) -> Any:
    return call.get(name) if isinstance(call, dict) else getattr(call, name, None)


def _calls_by_row(messages: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """``(tool name, raw arguments)`` of the call each row answers: the nearest preceding call with its id."""
    seen: dict[str, tuple[str, str]] = {}
    out: list[tuple[str, str]] = []
    for message in messages:
        is_row = isinstance(message, dict)
        out.append(seen.get(str(message.get("tool_call_id") or ""), ("unknown", "")) if is_row else ("unknown", ""))
        if is_row and message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                function = _field(call, "function") or {}
                name, arguments = _field(function, "name"), _field(function, "arguments")
                seen[str(_field(call, "id") or "")] = (name if isinstance(name, str) and name else "unknown",
                                                       arguments if isinstance(arguments, str) else "")
    return out


def _one_line(text: str, limit: int) -> str:
    line = " ".join(text.split())
    return line if len(line) <= limit else line[:limit - 3] + "..."


def summary_line(tool: str, arguments: str, text: str) -> str:
    """Tool name, the head of its arguments and the first line of its output: what a search shows."""
    first = next((line for line in text.splitlines() if line.strip()), "")
    parts = [tool, _one_line(arguments, ARGUMENT_HEAD_CHARS)]
    head = " ".join(part for part in parts if part)
    return f"{head} -> {_one_line(first, FIRST_LINE_CHARS)}" if first.strip() else head


def stub_archive(stub: Any) -> str | None:
    """The path a stub's `` — full result: <path>`` pointer names, or None when it has no pointer."""
    from tools.tool_result_storage import ARCHIVE_POINTER_SEP

    if not isinstance(stub, str) or ARCHIVE_POINTER_SEP not in stub:
        return None
    found = _POINTER_PATH_RE.match(stub.rsplit(ARCHIVE_POINTER_SEP, 1)[1])
    return found.group(1) if found else None


def content_hash(text: str) -> str:
    """The hash a copy is known by inside its lineage (of the text as stored, after redaction)."""
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def _known_copies(store: Any) -> tuple[set[str], set[str]]:
    """The content hashes and the archive paths of the ``tool`` rows this lineage holds."""
    shas: set[str] = set()
    archives: set[str] = set()
    for row in store.index():
        if row.get("kind") == "tool":
            if isinstance(row.get("sha"), str):
                shas.add(row["sha"])
            if isinstance(row.get("archive"), str):
                archives.add(row["archive"])
    return shas, archives


def copy_shortened_rows(store: Any, messages: list[dict[str, Any]], pruned: list[dict[str, Any]],
                        window: range) -> int:
    """One ``tool`` entry per tool row OUTSIDE *window* that a compaction's own prune shortened.

    The rows of the window go into episodes whole. A row of the protected head or of the tail stays in the
    prompt as the prune left it, so its original is copied here, or it would be in no entry and not in the
    prompt. The stub may name no archive (a compaction's prune need not write one): the row is copied all
    the same. Left out, as in the cold copy: a duplicate back-reference, a row that is already a stub, a
    row that is not text, a result this lineage already holds, and the result of a ``recall`` (its text is
    an entry already). Never raises.
    """
    from agent.redact import redact_derived_text
    from tools.tool_result_storage import has_archive_pointer

    if len(messages) != len(pruned):
        logger.warning("ctxpkg: the un-pruned rows do not line up with the pruned ones (%d and %d); the "
                       "originals of shortened rows outside the window are not copied", len(messages), len(pruned))
        return 0
    calls = _calls_by_row(messages)
    written = 0
    shas, archives = _known_copies(store)
    for index, (original, replacement) in enumerate(zip(messages, pruned)):
        try:
            if (index in window or not isinstance(original, dict) or original.get("role") != "tool"
                    or not isinstance(replacement, dict) or replacement.get("role") != "tool"
                    or original.get("tool_call_id") != replacement.get("tool_call_id")):
                continue
            body, stub = original.get("content"), replacement.get("content")
            if not isinstance(body, str) or not isinstance(stub, str) or stub == body or has_archive_pointer(body):
                continue
            tool, arguments = calls[index]
            if stub.startswith(DUPLICATE_STUB_PREFIX) or tool == "recall":
                continue
            archive = stub_archive(stub)
            text = redact_derived_text(body)
            sha = content_hash(text)
            if sha in shas or (archive is not None and archive in archives):
                continue
            store.write_episode(text, turn_first=0, turn_last=0, ids=extract_ids(text),
                                summary=summary_line(tool, redact_derived_text(arguments), text),
                                kind="tool", tool=tool, archive=archive, sha=sha)
            shas.add(sha)
            if archive is not None:
                archives.add(archive)
            written += 1
        except Exception:
            logger.debug("ctxpkg copy of shortened row %d failed; the compaction is unaffected", index, exc_info=True)
    return written


def copy_pruned_originals(store: Any, messages: list[dict[str, Any]], pruned: list[dict[str, Any]]) -> int:
    """Write one ``tool`` entry per tool row of *messages* the prune shortened; returns how many.

    A row counts when its content changed, its original is text that is not already a stub, and its new
    content carries the host's archive pointer. Left out: a duplicate back-reference (the newest copy of
    that output is still in the prompt, or is copied by its own row), an image-stripped row (its content
    is a list of parts, not text), a row the host put back whole, and a result this lineage already holds: the
    same content hash, or the same archive path (a ``read_file`` of an archive the store has a copy of).
    Never raises: a row that cannot be written is logged at DEBUG and the others are still tried.
    """
    from agent.redact import redact_derived_text
    from tools.tool_result_storage import has_archive_pointer

    if len(messages) != len(pruned):
        logger.debug("ctxpkg tool copy skipped: the prune changed the row count (%d to %d)",
                     len(messages), len(pruned))
        return 0
    calls = _calls_by_row(messages)
    written = 0
    # What this lineage already holds: a second prune of the same input, or a read-back of an archive the
    # store has a copy of, adds no second entry.
    shas, archives = _known_copies(store)
    for index, (original, replacement) in enumerate(zip(messages, pruned)):
        try:
            if (not isinstance(original, dict) or original.get("role") != "tool"
                    or not isinstance(replacement, dict)):
                continue
            body, stub = original.get("content"), replacement.get("content")
            if not isinstance(body, str) or stub == body or has_archive_pointer(body):
                continue
            archive = stub_archive(stub)
            if archive is None or stub.startswith(DUPLICATE_STUB_PREFIX):
                continue
            tool, arguments = calls[index]
            text = redact_derived_text(body)
            sha = content_hash(text)
            if sha in shas or archive in archives:
                continue
            store.write_episode(text, turn_first=0, turn_last=0, ids=extract_ids(text),
                                summary=summary_line(tool, redact_derived_text(arguments), text),
                                kind="tool", tool=tool, archive=archive, sha=sha)
            shas.add(sha)
            archives.add(archive)
            written += 1
        except Exception:
            logger.debug("ctxpkg tool copy failed for row %d; the prune is unaffected", index, exc_info=True)
    return written
