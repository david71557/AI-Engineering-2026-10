"""Session 10 — the recall-then-rerank pipeline and the SQL behind it.

``retrieve`` runs against a fake store and a fake reranker (no Postgres, no
torch): we assert the four configurations compose correctly. The store SQL is
compiled with the PostgreSQL dialect to check filters, threshold and the
full-text operators.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from sqlalchemy.dialects import postgresql

import app.dependencies as deps
from app.embedding_pipeline.store.repository import ChunkStore
from app.generation.rag.retrieval.pipeline import retrieve

DIM = 1536


class _FakeSession:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


def _row(chunk_id: int, *, distance: float = 0.3):
    return SimpleNamespace(
        id=chunk_id,
        document_id=chunk_id * 10,
        chunk_type="budget_component",
        content=f"chunk-{chunk_id}",
        metadata_={"client_sector": "ecommerce", "year": 2024, "budget_id": f"BUD-{chunk_id}"},
        distance=distance,
    )


class _FakeStore:
    def __init__(self, vector_rows, lexical_rows, candidates=12):
        self.vector_rows = vector_rows
        self.lexical_rows = lexical_rows
        self.candidates = candidates
        self.vector_calls: list[dict] = []
        self.lexical_calls: list[dict] = []

    async def search_filtered(self, session, **kwargs):
        self.vector_calls.append(kwargs)
        return self.vector_rows[: kwargs["top_k"]], self.candidates

    async def search_lexical(self, session, **kwargs):
        self.lexical_calls.append(kwargs)
        return self.lexical_rows[: kwargs["top_k"]]


class _FakeReranker:
    def __init__(self, scores_by_content):
        self.scores_by_content = scores_by_content
        self.seen: list[int] = []

    def rerank(self, query, candidates, *, top_n, text_of=lambda c: c.content):
        self.seen = [c.id for c in candidates]
        ranked = sorted(candidates, key=lambda c: self.scores_by_content[text_of(c)], reverse=True)
        return ranked[:top_n]


@pytest.fixture
def wire(monkeypatch):
    def _wire(store):
        monkeypatch.setattr(deps, "get_async_session_factory", lambda: _FakeSession)
        monkeypatch.setattr(deps, "get_chunk_store", lambda: store)

    return _wire


def _retrieve(**kwargs):
    return asyncio.run(
        retrieve(query_embedding=[0.0] * DIM, query_text="ecommerce checkout", **kwargs)
    )


def test_vector_no_rerank_is_the_session9_baseline(wire):
    store = _FakeStore(vector_rows=[_row(1), _row(2), _row(3)], lexical_rows=[])
    wire(store)

    result = _retrieve(search_mode="vector", rerank=False, top_k=2)

    assert [c.id for c in result.chunks] == [1, 2]
    assert result.chunks[0].budget_id == "BUD-1"
    assert result.chunks[0].sector == "ecommerce" and result.chunks[0].project_year == 2024
    assert result.low_confidence is False and result.candidates_evaluated == 12
    assert store.vector_calls[0]["top_k"] == 2  # no wide recall
    assert store.lexical_calls == []  # lexical branch untouched


def test_hybrid_fuses_both_branches_and_recalls_wide(wire):
    # Vector finds 1,2; only the keyword branch surfaces 3.
    store = _FakeStore(vector_rows=[_row(1), _row(2)], lexical_rows=[_row(3), _row(1)])
    wire(store)

    result = _retrieve(search_mode="hybrid", rerank=False, top_k=5, recall_k=50)

    ids = [c.id for c in result.chunks]
    assert set(ids) == {1, 2, 3}
    assert ids[0] == 1  # in BOTH branches → highest RRF score
    lexical_only = next(c for c in result.chunks if c.id == 3)
    assert lexical_only.distance == 1.0  # sentinel: never ranked by the vector branch
    assert store.vector_calls[0]["top_k"] == 50
    assert store.lexical_calls[0]["top_k"] == 50
    assert store.lexical_calls[0]["query_text"] == "ecommerce checkout"


def test_filters_reach_both_branches(wire):
    store = _FakeStore(vector_rows=[_row(1)], lexical_rows=[_row(1)])
    wire(store)

    _retrieve(search_mode="hybrid", sectors=["finance"], chunk_types=["budget_component"])

    for call in (store.vector_calls[0], store.lexical_calls[0]):
        assert call["sectors"] == ["finance"]
        assert call["chunk_types"] == ["budget_component"]


def test_rerank_recalls_wide_then_reorders_and_cuts(wire):
    store = _FakeStore(vector_rows=[_row(1), _row(2), _row(3)], lexical_rows=[])
    wire(store)
    reranker = _FakeReranker({"chunk-1": 0.1, "chunk-2": 0.5, "chunk-3": 0.9})

    result = _retrieve(
        search_mode="vector", rerank=True, top_k=1, recall_k=50, rerank_top_n=2, reranker=reranker
    )

    assert store.vector_calls[0]["top_k"] == 50  # wide recall even on vector mode
    assert reranker.seen == [1, 2, 3]  # the whole recall pool was rescored
    assert [c.id for c in result.chunks] == [3, 2]  # reranked order, cut to rerank_top_n


def test_hybrid_plus_rerank_rescores_the_fused_pool(wire):
    store = _FakeStore(vector_rows=[_row(1)], lexical_rows=[_row(2)])
    wire(store)
    reranker = _FakeReranker({"chunk-1": 0.2, "chunk-2": 0.8})

    result = _retrieve(search_mode="hybrid", rerank=True, rerank_top_n=5, reranker=reranker)

    assert set(reranker.seen) == {1, 2}
    assert [c.id for c in result.chunks] == [2, 1]


def test_soft_fail_when_nothing_is_retrieved(wire):
    store = _FakeStore(vector_rows=[], lexical_rows=[], candidates=7)
    wire(store)
    reranker = _FakeReranker({})

    result = _retrieve(search_mode="hybrid", rerank=True, reranker=reranker)

    assert result.chunks == [] and result.low_confidence is True
    assert result.candidates_evaluated == 7
    assert reranker.seen == []  # nothing to rerank


def test_db_failure_becomes_retrieval_error(wire):
    from app.generation.rag.errors import RetrievalError

    class _Broken(_FakeStore):
        async def search_filtered(self, session, **kwargs):
            raise ConnectionError("db down")

    wire(_Broken([], []))
    with pytest.raises(RetrievalError):
        _retrieve()


# --- SQL ------------------------------------------------------------------------


class _CapturingSession:
    def __init__(self) -> None:
        self.statements: list = []

    async def execute(self, stmt):
        self.statements.append(stmt)
        return SimpleNamespace(all=lambda: [], scalar_one=lambda: 0)


def _sql(stmt) -> str:
    return str(stmt.compile(dialect=postgresql.dialect()))


def test_search_filtered_applies_filters_and_threshold():
    session = _CapturingSession()
    asyncio.run(
        ChunkStore().search_filtered(
            session,
            query_vector=[0.0] * DIM,
            top_k=7,
            distance_threshold=0.6,
            sectors=["finance"],
            project_year_min=2023,
            chunk_types=["budget_component"],
        )
    )
    count_sql, search_sql = (_sql(s) for s in session.statements)
    assert "count(*)" in count_sql
    assert "<=>" in search_sql and "ORDER BY chunks.embedding <=>" in search_sql
    # sector (->> IN) + year (CAST(->> AS INTEGER) >=) on the JSONB metadata.
    assert search_sql.count("chunks.metadata ->>") == 2
    assert "AS INTEGER) >=" in search_sql
    assert "chunks.chunk_type IN" in search_sql
    params = session.statements[1].compile(dialect=postgresql.dialect()).params
    assert "client_sector" in params.values() and "year" in params.values()
    assert session.statements[1]._limit_clause.value == 7


def test_search_filtered_without_filters_has_no_where_on_metadata():
    session = _CapturingSession()
    asyncio.run(ChunkStore().search_filtered(session, query_vector=[0.0] * DIM))
    assert "chunks.metadata ->>" not in _sql(session.statements[1])


def test_search_lexical_uses_full_text_english_config():
    session = _CapturingSession()
    asyncio.run(
        ChunkStore().search_lexical(session, query_text="payments gateway", top_k=50)
    )
    sql = _sql(session.statements[0])
    # OR semantics: the AND tsquery from plainto_tsquery is rewritten '&' → '|'.
    assert "replace(CAST(plainto_tsquery(" in sql and "AS TEXT)" in sql
    params = session.statements[0].compile(dialect=postgresql.dialect()).params
    assert "&" in params.values() and "|" in params.values()
    assert "chunks.content_tsv @@" in sql
    assert "ts_rank_cd(chunks.content_tsv" in sql
    assert "DESC" in sql
    assert session.statements[0]._limit_clause.value == 50
