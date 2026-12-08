"""Unit tests for ``RagIngestService`` (Session 8) — no Postgres, no OpenAI.

A fake async session records what is added and whether the transaction
committed or rolled back; a fake OpenAI client counts ``embeddings.create``
calls. Covers: one batched embeddings call, add_all of every chunk, commit on
success, rollback (no orphan document) on embedder failure, 409 path.
"""
from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.embedding_pipeline.chunker import JSONStructuralChunker
from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.embedding_pipeline.ingest_service import DuplicateDocumentError, RagIngestService
from app.embedding_pipeline.schemas import Budget
from app.embedding_pipeline.store.models import ChunkRow, DocumentRow
from app.embedding_pipeline.store.repository import ChunkStore

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "budgets_sample.json"
DIM = 1536


@pytest.fixture(scope="module")
def budget() -> Budget:
    data = json.loads(SAMPLE.read_text(encoding="utf-8"))
    # Pick a multi-component budget so "one call for N chunks" is meaningful.
    raw = next(b for b in data if len(b["components"]) > 1)
    return Budget.model_validate(copy.deepcopy(raw))


class FakeEmbeddingsAPI:
    def __init__(self, error: Exception | None = None) -> None:
        self.calls: list[list[str]] = []
        self.error = error

    def create(self, *, model, input, **_):
        self.calls.append(list(input))
        if self.error:
            raise self.error
        return SimpleNamespace(data=[SimpleNamespace(embedding=[0.01] * DIM) for _ in input])


class FakeTx:
    def __init__(self, session: "FakeSession") -> None:
        self._s = session

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        if exc_type is None:
            self._s.committed = True
        else:
            self._s.rolled_back = True
            self._s.added.clear()  # what a real rollback discards
        return False


class FakeSession:
    def __init__(self, existing_id: int | None = None) -> None:
        self.existing_id = existing_id
        self.added: list = []
        self.add_all_calls = 0
        self.committed = False
        self.rolled_back = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def begin(self) -> FakeTx:
        return FakeTx(self)

    async def execute(self, _stmt):
        return SimpleNamespace(scalar_one_or_none=lambda: self.existing_id)

    def add(self, obj) -> None:
        self.added.append(obj)

    def add_all(self, objs) -> None:
        self.add_all_calls += 1
        self.added.extend(objs)

    async def flush(self) -> None:
        for obj in self.added:
            if isinstance(obj, DocumentRow) and obj.id is None:
                obj.id = 42


def make_service(session: FakeSession, api: FakeEmbeddingsAPI) -> RagIngestService:
    embedder = OpenAIEmbedder(client=SimpleNamespace(embeddings=api))
    return RagIngestService(
        chunker=JSONStructuralChunker(),
        embedder=embedder,
        session_factory=lambda: session,
        store=ChunkStore(),
    )


def run_ingest(service: RagIngestService, budget: Budget):
    return asyncio.run(
        service.ingest(
            source_path="data/budgets/budget_2024_q1_fintech.json",
            document_type="historical_budget",
            budget=budget,
        )
    )


def test_ingest_persists_document_and_chunks_in_one_commit(budget):
    session, api = FakeSession(), FakeEmbeddingsAPI()
    response = run_ingest(make_service(session, api), budget)

    n = len(budget.components)
    assert response.document_id == 42
    assert response.chunks_created == n
    assert response.embedding_dimension == DIM
    assert response.ingestion_time_ms >= 0

    # One embeddings.create with every chunk as input — not one per chunk.
    assert len(api.calls) == 1 and len(api.calls[0]) == n

    docs = [o for o in session.added if isinstance(o, DocumentRow)]
    chunks = [o for o in session.added if isinstance(o, ChunkRow)]
    assert len(docs) == 1 and docs[0].source_path.endswith("fintech.json")
    assert len(chunks) == n and session.add_all_calls == 1
    assert all(c.document_id == 42 and len(c.embedding) == DIM for c in chunks)
    assert chunks[0].metadata_["chunk_id"].startswith(budget.budget_id + "::")
    assert session.committed and not session.rolled_back


def test_embedder_failure_rolls_back_without_orphan_document(budget):
    session = FakeSession()
    api = FakeEmbeddingsAPI(error=RuntimeError("embeddings API down"))
    with pytest.raises(RuntimeError):
        run_ingest(make_service(session, api), budget)

    assert session.rolled_back and not session.committed
    assert session.added == []  # the flushed document row is discarded


def test_duplicate_source_path_raises_before_embedding(budget):
    session, api = FakeSession(existing_id=7), FakeEmbeddingsAPI()
    with pytest.raises(DuplicateDocumentError) as info:
        run_ingest(make_service(session, api), budget)

    assert info.value.document_id == 7
    assert api.calls == []  # no tokens billed for a duplicate
    assert not session.committed
