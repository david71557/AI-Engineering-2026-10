"""Unit tests for ``SemanticRetriever`` and the ``ChunkStore.search`` SQL.

No Postgres, no OpenAI: a fake embeddings client and a fake session that
captures the statement. The SQL is compiled with the PostgreSQL dialect to
check it uses the cosine operator ``<=>`` in both SELECT and ORDER BY.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from sqlalchemy.dialects import postgresql

from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.embedding_pipeline.retriever import SemanticRetriever
from app.embedding_pipeline.store.repository import ChunkStore

DIM = 1536


class FakeEmbeddingsAPI:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def create(self, *, model, input, **_):
        self.calls.append({"model": model, "input": list(input)})
        return SimpleNamespace(data=[SimpleNamespace(embedding=[0.01] * DIM) for _ in input])


class FakeSession:
    def __init__(self, rows) -> None:
        self.rows = rows
        self.statements: list = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def execute(self, stmt):
        self.statements.append(stmt)
        return SimpleNamespace(all=lambda: self.rows)


def _row(id_, distance):
    return SimpleNamespace(
        id=id_,
        document_id=1,
        chunk_type="budget_component",
        content=f"chunk {id_}",
        metadata_={"chunk_id": f"BUD-2024-001::AUTH-00{id_}"},
        distance=distance,
    )


def test_retriever_embeds_query_with_ingest_model_and_maps_rows():
    api = FakeEmbeddingsAPI()
    session = FakeSession([_row(1, 0.1), _row(2, 0.25)])
    retriever = SemanticRetriever(
        embedder=OpenAIEmbedder(client=SimpleNamespace(embeddings=api)),
        session_factory=lambda: session,
        store=ChunkStore(),
    )

    response = asyncio.run(retriever.search(query="OAuth fintech", k=2))

    assert api.calls == [{"model": "text-embedding-3-small", "input": ["OAuth fintech"]}]
    assert [h.chunk_id for h in response.results] == [1, 2]
    assert response.results[0].distance == 0.1
    assert response.results[0].metadata["chunk_id"] == "BUD-2024-001::AUTH-001"
    assert response.k == 2 and response.search_time_ms >= 0


def test_store_search_orders_by_cosine_distance_with_limit():
    session = FakeSession([])
    asyncio.run(ChunkStore().search(session, query_vector=[0.0] * DIM, k=7))

    sql = str(session.statements[0].compile(dialect=postgresql.dialect()))
    assert sql.count("<=>") == 2  # SELECT ... AS distance + ORDER BY
    assert "ORDER BY chunks.embedding <=>" in sql
    assert "LIMIT" in sql
    assert session.statements[0]._limit_clause.value == 7
