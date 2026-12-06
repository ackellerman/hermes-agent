"""Cosine over stored ``ctxpkg`` vectors (little-endian float32 blobs, L2-normalised, so a dot product).

numpy does the product when it imports; it is not a dependency of the core install (``pyproject.toml`` lists
it only under optional extras), so without it the same product is computed with the standard library. Both
give the same order. Stdlib only and no relative import: a self-check can load this file by path.
"""

from __future__ import annotations

import struct
from operator import mul


def cosines_pure(blobs: list[bytes], query: bytes) -> list[float]:
    """Dot product of *query* with each blob, standard library only. Every blob must have *query*'s length."""
    count = len(query) // 4
    layout = f"<{count}f"
    values = struct.unpack(layout, query)
    return [float(sum(map(mul, struct.unpack(layout, blob), values))) for blob in blobs]


def cosines(blobs: list[bytes], query: bytes) -> list[float]:
    """Dot product of *query* with each blob; numpy when available."""
    if not blobs:
        return []
    try:
        import numpy
    except Exception:  # not installed, or broken: the standard-library path gives the same numbers
        return cosines_pure(blobs, query)
    matrix = numpy.frombuffer(b"".join(blobs), dtype="<f4").reshape(len(blobs), -1)
    return [float(score) for score in matrix @ numpy.frombuffer(query, dtype="<f4")]
