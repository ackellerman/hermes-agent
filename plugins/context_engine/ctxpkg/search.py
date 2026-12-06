"""Hybrid search over the ``ctxpkg`` index: keyword (FTS5 ``bm25``) and meaning (cosine), merged by rank.

Each side gives its best ``CANDIDATES`` (30) live entries; the two lists are merged by reciprocal rank
(``1 / (RRF_K + rank)``, ``RRF_K`` = 60) and cut to ``limit``. The meaning side embeds the query once
(``embed.QUERY_TIMEOUT_SECONDS``) and takes a dot product over the stored, normalised vectors of the
configured model (``vectors.py``: numpy when it imports, the standard library otherwise); an entry counts
there only with a cosine above zero. Rows without a vector are ranked by keyword alone.

On any failure of the meaning side (no model configured, the service down, asleep or slow, a query vector whose length differs from the stored ones) the answer is keyword-only and says so:
``{"mode": "keyword", ...}``. ``search`` never raises, never creates the database and returns no entry text.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

from . import embed as _embed
from . import index as _index
from . import vectors as _vectors

logger = logging.getLogger(__name__)

RRF_K = 60
CANDIDATES = 30
_COLUMNS = ("id", "lineage", "ref", "kind", "created_at", "expires_at", "flagged", "recalls", "skill", "chars",
            "summary", "tool")


def _by_meaning(base: Path | str, query: str, settings: _embed.EmbedSettings, moment: float,
                timeout: float) -> list[int] | None:
    """Entry ids by falling cosine (at most ``CANDIDATES``), or None when the meaning side is not usable."""
    with closing(_index.connect(base)) as connection:
        rows = connection.execute(
            "SELECT id, vector FROM entries WHERE embed_model=? AND vector IS NOT NULL"
            " AND (expires_at IS NULL OR expires_at > ?) ORDER BY id", (settings.model, moment)).fetchall()
    if not rows:
        return None
    vector = _embed.embed_text(settings, settings.query_prefix + query, timeout)
    rows = [(entry_id, blob) for entry_id, blob in rows if len(blob) == len(vector)]
    if not rows:
        raise _embed.EmbedError("the query vector's length differs from the stored vectors'")
    scores = _vectors.cosines([blob for _, blob in rows], vector)
    order = sorted(range(len(rows)), key=lambda position: (-scores[position], rows[position][0]))
    return [rows[position][0] for position in order[:CANDIDATES] if scores[position] > 0.0]


def search(base: Path | str, query: str, *, limit: int = 5, settings: _embed.EmbedSettings | None = None,
           now: float | None = None, timeout: float = _embed.QUERY_TIMEOUT_SECONDS) -> dict[str, Any]:
    """``{"mode": "hybrid"|"keyword", "results": [entry rows, best first]}`` for *query*."""
    answer: dict[str, Any] = {"mode": "keyword", "results": []}
    try:
        if not isinstance(query, str) or not query.strip() or not _index.index_path(base).exists():
            return answer
        settings = settings or _embed.EmbedSettings()
        moment = time.time() if now is None else float(now)
        keyword = [row["id"] for row in _index.match(base, query, limit=CANDIDATES, now=moment)]
        meaning: list[int] | None = None
        if settings.enabled:
            try:
                meaning = _by_meaning(base, query.strip(), settings, moment, timeout)
            except Exception as exc:
                logger.debug("ctxpkg meaning search unavailable, answering by keyword: %s", exc)
        scores: dict[int, float] = {}
        for ranked in (keyword, meaning or []):
            for rank, entry_id in enumerate(ranked, 1):
                scores[entry_id] = scores.get(entry_id, 0.0) + 1.0 / (RRF_K + rank)
        best = sorted(scores, key=lambda entry_id: (-scores[entry_id], entry_id))[:max(1, int(limit))]
        if not best:
            answer["mode"] = "hybrid" if meaning is not None else "keyword"
            return answer
        with closing(_index.connect(base)) as connection:
            connection.row_factory = sqlite3.Row
            marks = ",".join("?" for _ in best)
            found = {row["id"]: dict(row) for row in connection.execute(
                f"SELECT {', '.join(_COLUMNS)} FROM entries WHERE id IN ({marks})"  # only '?' marks are interpolated
                " AND (expires_at IS NULL OR expires_at > ?)", (*best, moment)).fetchall()}
        results = []
        for entry_id in best:
            if entry_id in found:
                results.append({**found[entry_id], "score": scores[entry_id]})
        return {"mode": "hybrid" if meaning is not None else "keyword", "results": results}
    except Exception:
        logger.debug("ctxpkg search failed", exc_info=True)
        return {"mode": "keyword", "results": []}
