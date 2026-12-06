"""Embeddings for the ``ctxpkg`` index: a stdlib client for one ``POST <url>/v1/embeddings`` endpoint.

Settings (``ctxpkg.embed.*``): ``url`` (default ``http://127.0.0.1:8083``), ``model`` (sent as the ``model``
field; no default: the model is chosen by the plan's spike, and with none configured this module makes no
call at all) and ``query_prefix`` (prepended to a search query only). Every text sent is cut to ``MAX_CHARS``
(8,000, standing in for the model's maximum input); a redirect is an error and is never followed. Pooling is a flag of the server, not of this client.

One vector per entry, embedded from its summary, its ids and the first 3,000 and last 1,000 characters of its
text, cut by characters; stored L2-normalised as little-endian float32 in ``entries.vector`` with the model's
name in ``entries.embed_model``. A row whose ``embed_model`` is not the configured model counts as having no
vector.

``embed_missing`` is the one mechanism that fills vectors: at most ``MISSING_LIMIT`` live rows a call.

An input over the model's window is refused by llama-server in two ways, and both are read as "halve it":
HTTP 400 ``exceed_context_size_error`` ("request (N tokens) exceeds the available context size") and HTTP
500 "input (N tokens) is too large to process". The text is halved until it fits or would go under
``MIN_CHARS`` (500); then that row is refused.

A row the server refuses (HTTP 400, 413, 422 or 500) is passed over and the pass goes on. It is marked in
the columns there are: ``embed_model`` = ``<model>#failed-<n>`` with no vector. A marked row is tried after
the rows never refused; *n* goes up by one a pass, but only in a pass that has shown the service works (a
vector of this model is stored, or the pass embedded a row); at ``MAX_ROW_FAILURES`` (3) the row is not
sent again. Keyword search finds it all the same. A rewrite of the entry or another model starts it afresh.
A failure of the service (no answer, a timeout, any other status, a vector of another length) stops the
pass and marks nothing, and so do ``MAX_ROW_FAILURES`` refusals in a row before anything was embedded.

Nothing here raises to a caller except ``embed_text`` (``EmbedError``); ``embed_missing`` answers a dict.
"""

from __future__ import annotations

import http.client
import json
import logging
import math
import socket
import sqlite3
import struct
import threading
import time
import urllib.parse
from contextlib import closing, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from . import index as _index

logger = logging.getLogger(__name__)

DEFAULT_URL = "http://127.0.0.1:8083"
# The cut applied to every text sent (it stands in for the model's maximum input). A constant, not a setting.
MAX_CHARS = 8_000
HEAD_CHARS = 3_000
TAIL_CHARS = 1_000
MISSING_LIMIT = 20
MISSING_TIMEOUT_SECONDS = 5.0
# Halving an over-window text stops before it would go under this many characters.
MIN_CHARS = 500
# Refusals after which a row is not sent again (``<model>#failed-3`` in ``entries.embed_model``).
MAX_ROW_FAILURES = 3
FAILED_MARK = "#failed-"
# The statuses that speak of the input, not of the service.
# A 500 is the service's (llama-server answers an over-window input with 400): it stops the pass, marks nothing.
_ROW_STATUSES = (400, 413, 422)
_OVER_WINDOW = ("too large", "exceed_context_size", "exceeds the available context size")
# All the requests of one ``embed_missing`` call together: what one compaction may spend on embeddings.
MISSING_BUDGET_SECONDS = 5.0
QUERY_TIMEOUT_SECONDS = 3.0
_MAX_RESPONSE_BYTES = 8_000_000


class EmbedError(Exception):
    """The embedding endpoint could not give a usable vector."""


class _Refused(EmbedError):
    """The endpoint answered, and refused this input (a status of ``_ROW_STATUSES``)."""


class _TooLarge(_Refused):
    """The endpoint refused the input as over the model's window."""


@dataclass(frozen=True)
class EmbedSettings:
    """The ``ctxpkg.embed`` leaves."""

    url: str = DEFAULT_URL
    model: str = ""
    query_prefix: str = ""

    @property
    def enabled(self) -> bool:
        return bool(self.model and self.url)


def read_settings(raw: Any) -> EmbedSettings:
    """``EmbedSettings`` from the ``ctxpkg.embed`` config block; each bad leaf falls back to its default."""
    block = raw if isinstance(raw, dict) else {}
    url = block.get("url")
    url = url.strip().rstrip("/") if isinstance(url, str) else ""
    if not url.lower().startswith(("http://", "https://")):
        url = DEFAULT_URL
    model = block.get("model")
    prefix = block.get("query_prefix")
    return EmbedSettings(url=url, model=model.strip() if isinstance(model, str) else "",
                         query_prefix=prefix if isinstance(prefix, str) else "")


def redact(text: str) -> str:
    """*text* through the host's strict redaction for text that outlives a compaction (``agent.redact``)."""
    from agent.redact import redact_derived_text

    return redact_derived_text(text) if text else text


def entry_text(summary: str, ids: Iterable[str], text: str, max_chars: int = MAX_CHARS) -> str:
    """What is embedded for one entry: summary, ids, then the head and the tail of the text, cut by characters."""
    body = text if len(text) <= HEAD_CHARS + TAIL_CHARS else f"{text[:HEAD_CHARS]}\n{text[-TAIL_CHARS:]}"
    parts = [summary.strip() if isinstance(summary, str) else "", " ".join(str(value) for value in ids), body]
    return "\n".join(part for part in parts if part)[:max(1, int(max_chars))]


def _shut(connection: http.client.HTTPConnection, expired: threading.Event) -> None:
    """The deadline of one request: mark it and shut the socket, which ends a blocked read at once."""
    expired.set()
    sock = connection.sock
    if sock is not None:
        with suppress(OSError):
            sock.shutdown(socket.SHUT_RDWR)
    with suppress(Exception):
        connection.close()


def _request(settings: EmbedSettings, text: str, timeout: float) -> list[Any]:
    """One ``POST <url>/v1/embeddings``, over in *timeout* seconds by the wall clock.

    A socket timeout bounds one read, not the request: a server that sends a byte now and then would hold
    the caller for as long as it likes. So a timer shuts the socket at the deadline, whatever the server is
    doing (connecting, sending headers, sending the body). A redirect is an error and is never followed:
    ``http.client`` follows none, and any status but 200 is refused.
    """
    parts = urllib.parse.urlsplit(settings.url.strip())
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        raise EmbedError(f"embed.url must be http or https, got {settings.url!r}")
    payload = json.dumps({"model": settings.model, "input": [text]}).encode("utf-8")
    limit = max(0.001, float(timeout))
    factory = http.client.HTTPSConnection if parts.scheme.lower() == "https" else http.client.HTTPConnection
    expired = threading.Event()
    try:
        connection = factory(parts.hostname, parts.port, timeout=limit)
    except (OSError, ValueError) as exc:
        raise EmbedError(f"{type(exc).__name__}: {exc}") from exc
    timer = threading.Timer(limit, _shut, (connection, expired))
    timer.daemon = True
    timer.start()
    try:
        connection.request("POST", f"{parts.path.rstrip('/')}/v1/embeddings", body=payload,
                           headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        status = response.status
        raw = response.read(_MAX_RESPONSE_BYTES if status == 200 else 4000)
    except (OSError, ValueError, http.client.HTTPException) as exc:
        if expired.is_set():
            raise EmbedError(f"no answer within {limit:.1f} s") from exc
        raise EmbedError(f"{type(exc).__name__}: {exc}") from exc
    finally:
        timer.cancel()
        with suppress(Exception):
            connection.close()
    if expired.is_set():
        raise EmbedError(f"no answer within {limit:.1f} s")
    if status != 200:
        detail = raw.decode("utf-8", "replace")
        if any(mark in detail.lower() for mark in _OVER_WINDOW):
            raise _TooLarge(f"HTTP {status}: {detail[:200]}")
        if status in _ROW_STATUSES:
            raise _Refused(f"HTTP {status}: {detail[:200]}")
        raise EmbedError(f"HTTP {status}: {detail[:200]}")
    try:
        data = json.loads(raw)
        vector = data["data"][0]["embedding"]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise EmbedError("the answer holds no data[0].embedding") from exc
    if not isinstance(vector, list):
        raise EmbedError("data[0].embedding is not a list")
    return vector


def _pack(vector: list[Any]) -> bytes:
    """*vector* L2-normalised as little-endian float32; raises ``EmbedError`` for anything that is not one."""
    if not vector or any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in vector):
        raise EmbedError("the embedding is empty or not numeric")
    values = [float(value) for value in vector]
    norm = math.sqrt(sum(value * value for value in values))
    if not math.isfinite(norm) or norm <= 0.0:
        raise EmbedError("the embedding has no finite, non-zero length")
    return struct.pack(f"<{len(values)}f", *(value / norm for value in values))


def embed_text(settings: EmbedSettings, text: str, timeout: float) -> bytes:
    """One normalised float32 vector for *text*, in *timeout* seconds by the wall clock for all its requests.

    A text the endpoint refuses as over its window is halved and sent again, until it fits or the next half
    would be under ``MIN_CHARS``; then the refusal is raised.
    """
    if not settings.enabled:
        raise EmbedError("no embedding model is configured (ctxpkg.embed.model)")
    text = text[:MAX_CHARS]
    deadline = time.monotonic() + max(0.001, float(timeout))
    while True:
        left = deadline - time.monotonic()
        if left <= 0.0:
            raise EmbedError(f"no answer within {float(timeout):.1f} s")
        try:
            return _pack(_request(settings, text, left))
        except _TooLarge:
            if len(text) // 2 < MIN_CHARS:
                raise
            text = text[:len(text) // 2]


def stored_length(connection: sqlite3.Connection, model: str) -> int | None:
    """The byte length of a vector already stored for *model*, or None when there is none."""
    row = connection.execute(
        "SELECT length(vector) FROM entries WHERE embed_model=? AND vector IS NOT NULL LIMIT 1", (model,)).fetchone()
    return int(row[0]) if row is not None and row[0] else None


def embed_missing(base: Path | str, settings: EmbedSettings, *, limit: int = MISSING_LIMIT,
                  timeout: float = MISSING_TIMEOUT_SECONDS, now: float | None = None,
                  budget: float = MISSING_BUDGET_SECONDS) -> dict[str, Any]:
    """Embed live rows that have no vector from the configured model; never raises.

    Answers ``{"status": "off"|"absent", "embedded": 0}`` when there is nothing to call, else
    ``{"status": "ok", "embedded": n, "failed": bool}`` with ``error`` beside a failure, and ``skipped``
    (the rows the server refused in this call) when there are any. ``failed`` is a pass that was stopped:
    by a failure of the service, or by ``MAX_ROW_FAILURES`` refusals in a row with nothing embedded. A
    refused row is passed over and marked (see the module's text). No database transaction is held across
    a request.

    *budget* seconds bound all the requests of the call together: the deadline is checked before each
    request, and a request gets no longer than what is left of it. A call that ran out answers
    ``"budget_spent": True`` (not a failure); the rows it left are taken by the next call.
    """
    if not settings.enabled:
        return {"status": "off", "embedded": 0}
    if not _index.index_path(base).exists():
        return {"status": "absent", "embedded": 0}
    embedded = 0
    deadline = time.monotonic() + max(0.0, float(budget))
    limit = max(1, int(limit))
    mark = settings.model + FAILED_MARK
    refused: list[tuple[int, str, str, int]] = []
    works = False

    def answer(**extra: Any) -> dict[str, Any]:
        """The call's answer, after the refused rows are marked (one more failure each when the service
        was seen to work, the same count otherwise: a marked row is tried after the others)."""
        if refused:
            with suppress(Exception), closing(_index.connect(base)) as connection:
                for entry_id, lineage, ref, count in refused:
                    connection.execute(
                        "UPDATE entries SET embed_model=?, vector=NULL WHERE id=? AND lineage=? AND ref=?"
                        " AND (vector IS NULL OR embed_model IS NOT ?)",
                        (f"{mark}{min(MAX_ROW_FAILURES, count + (1 if works else 0))}", entry_id, lineage, ref,
                         settings.model))
            extra["skipped"] = len(refused)
        return {"status": "ok", "embedded": embedded, "failed": False, **extra}

    try:
        moment = time.time() if now is None else float(now)
        with closing(_index.connect(base)) as connection:
            # Rows never refused first, then the refused ones; a row at MAX_ROW_FAILURES is left out. A
            # refused row does not use the call's limit up, so more rows are read than may be embedded.
            rows = connection.execute(
                "SELECT id, lineage, ref, summary, ids, embed_model FROM entries"
                " WHERE (vector IS NULL OR embed_model IS NOT ?) AND embed_model IS NOT ?"
                " AND (expires_at IS NULL OR expires_at > ?)"
                " ORDER BY (embed_model IS NOT NULL AND substr(embed_model, 1, ?) = ?), id LIMIT ?",
                (settings.model, f"{mark}{MAX_ROW_FAILURES}", moment, len(mark), mark, 2 * limit)).fetchall()
            length = stored_length(connection, settings.model)
        # Only a row embedded in this pass shows the service works; a vector stored earlier does not.
        works = False
        for entry_id, lineage, ref, summary, ids_json, marked in rows:
            if embedded >= limit:
                break
            path = _index.episode_file(base, lineage, ref)
            try:
                # A file over the cap is not read: the entry is embedded from its summary and ids alone.
                small = path is not None and path.stat().st_size <= _index.MAX_EPISODE_BYTES
                body = path.read_text(encoding="utf-8") if small else ""
            except (OSError, UnicodeDecodeError):
                body = ""
            try:
                ids = json.loads(ids_json or "[]")
            except ValueError:
                ids = []
            # What is sent passes the host's redaction: a file written before step 11, or by hand, may hold
            # a credential, and so may a summary or an id an older version stored.
            text = redact(entry_text(redact(summary or ""), [redact(str(value)) for value in ids]
                                     if isinstance(ids, list) else [], redact(body)))
            if not text:
                continue
            left = deadline - time.monotonic()
            if left <= 0.0:
                return answer(budget_spent=True)
            try:
                vector = embed_text(settings, text, min(float(timeout), left))
                if length is not None and len(vector) != length:
                    raise EmbedError(f"vector length {len(vector) // 4} differs from the stored {length // 4}")
            except EmbedError as exc:
                logger.debug("ctxpkg embedding failed for %s/%s: %s", lineage, ref, exc)
                if time.monotonic() >= deadline:  # the request was cut by the budget, not refused
                    return answer(budget_spent=True)
                if not isinstance(exc, _Refused):  # the service, not this row: stop, and count nothing
                    return answer(failed=True, error=str(exc))
                count = 0
                if isinstance(marked, str) and marked.startswith(mark) and marked[len(mark):].isdigit():
                    count = int(marked[len(mark):])
                refused.append((entry_id, lineage, ref, count))
                if not embedded and len(refused) >= MAX_ROW_FAILURES:
                    return answer(failed=True, error=str(exc))
                continue
            length = len(vector)
            works = True
            with closing(_index.connect(base)) as connection:
                connection.execute(
                    "UPDATE entries SET embed_model=?, vector=? WHERE id=? AND lineage=? AND ref=?"
                    " AND (vector IS NULL OR embed_model IS NOT ?)",
                    (settings.model, vector, entry_id, lineage, ref, settings.model))
            embedded += 1
        return answer()
    except Exception as exc:
        logger.debug("ctxpkg embed_missing failed", exc_info=True)
        return {"status": "ok", "embedded": embedded, "failed": True, "error": f"{type(exc).__name__}: {exc}"}
