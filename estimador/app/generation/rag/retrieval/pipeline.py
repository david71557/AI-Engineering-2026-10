"""Recall-then-rerank retrieval pipeline (Session 10).

The single ``retrieve()`` entrypoint composes the four configurations the
exercise measures, behind two switches the caller resolves
(request param → runtime override → settings):

* ``search_mode="vector"`` — dense k-NN only (the Session 9 behaviour).
* ``search_mode="hybrid"`` — dense + lexical branches fused with RRF.
* ``rerank=False`` — keep the top ``top_k`` of the recall ordering.
* ``rerank=True``  — recall WIDE (``recall_k``, e.g. 50), let the cross-encoder
  rescore, keep the top ``rerank_top_n`` (e.g. 5). The recall stage's only job
  is not to lose the relevant document; the reranker's job is to float it up.

It returns the same :class:`RetrievalResult` contract for every configuration,
so the orchestrator and the API do not care which one ran.
"""

from __future__ import annotations

import asyncio
import time

import structlog

from app.generation.rag.errors import RetrievalError
from app.generation.rag.retrieval.fusion import reciprocal_rank_fusion
from app.generation.rag.schemas import RetrievalResult, RetrievedChunk

log = structlog.get_logger()

# Distance assigned to a candidate surfaced ONLY by the lexical branch (it never
# entered the vector ranking, so it has no cosine distance). 1.0 = "far" in
# cosine terms; a display/sentinel value — fusion and reranking ignore it.
_NO_VECTOR_DISTANCE = 1.0


def _row_to_chunk(row, *, distance: float) -> RetrievedChunk:
    """Map a DB row (vector or lexical) onto the typed retrieval contract."""
    metadata = row.metadata_ or {}
    return RetrievedChunk(
        id=row.id,
        content=row.content,
        sector=str(metadata.get("client_sector", "unknown")),
        project_year=int(metadata.get("year", 0) or 0),
        chunk_type=row.chunk_type,
        distance=distance,
        budget_id=metadata.get("budget_id"),
    )


async def retrieve(
    *,
    query_embedding: list[float],
    query_text: str,
    search_mode: str = "vector",
    rerank: bool = False,
    top_k: int = 10,
    recall_k: int = 50,
    rerank_top_n: int = 5,
    distance_threshold: float = 0.6,
    rrf_k: int = 60,
    sectors: list[str] | None = None,
    project_year_min: int | None = None,
    project_year_max: int | None = None,
    chunk_types: list[str] | None = None,
    reranker=None,
) -> RetrievalResult:
    """Run vector/hybrid retrieval with optional cross-encoder reranking.

    ``query_text`` feeds the lexical branch and the reranker (which scores the
    raw text against each candidate). ``reranker`` is injectable for tests; when
    ``None`` and ``rerank`` is True it comes from the composition root.

    Returns the results best-first (cross-encoder order when reranking, else
    distance/RRF order). ``low_confidence`` is True (soft-fail) when nothing was
    retrieved at all. Raises :class:`RetrievalError` on DB failure.
    """
    from app.dependencies import get_async_session_factory, get_chunk_store

    session_factory = get_async_session_factory()
    store = get_chunk_store()
    started = time.perf_counter()

    # Recall wide whenever a later stage (fusion or rerank) re-sorts; recall
    # exactly top_k only on the plain vector path, where the order is final.
    wide = rerank or search_mode == "hybrid"
    vector_limit = recall_k if wide else top_k

    try:
        async with session_factory() as session:
            vector_rows, candidates_evaluated = await store.search_filtered(
                session,
                query_vector=query_embedding,
                top_k=vector_limit,
                distance_threshold=distance_threshold,
                sectors=sectors,
                project_year_min=project_year_min,
                project_year_max=project_year_max,
                chunk_types=chunk_types,
            )
            lexical_rows = []
            if search_mode == "hybrid":
                lexical_rows = await store.search_lexical(
                    session,
                    query_text=query_text,
                    top_k=recall_k,
                    sectors=sectors,
                    project_year_min=project_year_min,
                    project_year_max=project_year_max,
                    chunk_types=chunk_types,
                )
    except Exception as exc:  # noqa: BLE001 — DB/connection failure.
        log.error("rag_retrieve_failed", error_type=type(exc).__name__, error=str(exc)[:200])
        raise RetrievalError("Vector store query failed.") from exc

    # Candidate pool (id → chunk); the vector distance wins over the lexical
    # sentinel when an id appears in both branches.
    candidates: dict[int, RetrievedChunk] = {}
    for row in vector_rows:
        candidates[row.id] = _row_to_chunk(row, distance=float(row.distance))
    for row in lexical_rows:
        candidates.setdefault(row.id, _row_to_chunk(row, distance=_NO_VECTOR_DISTANCE))

    # Recall ordering: RRF for hybrid, raw distance order for vector.
    if search_mode == "hybrid":
        fused = reciprocal_rank_fusion(
            [[row.id for row in vector_rows], [row.id for row in lexical_rows]],
            k=rrf_k,
        )
        ordered = [candidates[chunk_id] for chunk_id, _score in fused]
    else:
        ordered = [candidates[row.id] for row in vector_rows]

    if rerank and ordered:
        if reranker is None:
            from app.dependencies import get_reranker

            reranker = get_reranker()
        final = await asyncio.to_thread(
            reranker.rerank, query_text, ordered[:recall_k], top_n=rerank_top_n
        )
    else:
        final = ordered[:top_k]

    log.info(
        "rag_retrieve_done",
        search_mode=search_mode,
        rerank=rerank,
        vector_hits=len(vector_rows),
        lexical_hits=len(lexical_rows),
        results=len(final),
        candidates_evaluated=candidates_evaluated,
        search_time_ms=int((time.perf_counter() - started) * 1000),
    )
    return RetrievalResult(
        chunks=final,
        low_confidence=not final,
        candidates_evaluated=candidates_evaluated,
    )
