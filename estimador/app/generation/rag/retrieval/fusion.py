"""Reciprocal Rank Fusion (RRF) — combine independent rankings into one.

RRF fuses rankings by POSITION, not by score, which is exactly what we need when
the two branches produce incomparable scores: cosine distance (lower = better)
from the vector branch and ``ts_rank_cd`` (higher = better) from the lexical one.
Normalising both onto a shared scale is fiddly and corpus-dependent; RRF only
trusts the order each branch puts things in.

Score of a document = ``sum(1 / (k + rank))`` over every ranking it appears in
(0-based rank). A large ``k`` flattens the curve so a document must rank well in
*both* branches to win; a small ``k`` lets a single #1 dominate. 60 is the value
from Cormack et al. and a sane default.

Pure and synchronous on purpose — trivially unit-testable, no I/O.
"""

from __future__ import annotations

DEFAULT_RRF_K = 60


def reciprocal_rank_fusion(
    rankings: list[list[int]],
    *,
    k: int = DEFAULT_RRF_K,
) -> list[tuple[int, float]]:
    """Fuse several id rankings into one, best first.

    ``rankings`` holds one list of chunk ids per branch, each ordered best→worst;
    an empty branch adds no score and duplicate ids within one ranking count only
    at their first (best) position. Returns ``(chunk_id, fused_score)`` sorted by
    score descending, ties broken by ascending id (deterministic output).
    """
    if k <= 0:
        raise ValueError("RRF smoothing constant k must be positive")

    scores: dict[int, float] = {}
    for ranking in rankings:
        seen: set[int] = set()
        for position, chunk_id in enumerate(ranking):
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + position)

    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
