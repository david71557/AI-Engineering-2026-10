"""Ingest orchestration (Session 8): chunk → embed → persist, in ONE transaction.

Steps, all inside a single async SQLAlchemy session/transaction:

1. Check no document with that ``source_path`` exists (→ 409 otherwise).
2. Create the ``documents`` row (flushed, not committed, to get its id).
3. Run the structural chunker over the budget JSON.
4. Embed every chunk in batch — one ``embeddings.create`` with an array of
   inputs, not one call per chunk.
5. Create all ``chunks`` rows with ``add_all``.
6. Commit.

The single transaction is the point: if the embeddings API fails after the
document row was flushed, everything rolls back and no orphan ``documents``
row without chunks survives.
"""

from __future__ import annotations

import asyncio
import time

import structlog
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.embedding_pipeline.chunker import JSONStructuralChunker
from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.embedding_pipeline.schemas import Budget, IngestResponse
from app.embedding_pipeline.store.repository import ChunkStore

log = structlog.get_logger()


class DuplicateDocumentError(Exception):
    """A document with the same ``source_path`` is already ingested."""

    def __init__(self, document_id: int) -> None:
        super().__init__(f"Document already ingested (id={document_id})")
        self.document_id = document_id


class RagIngestService:
    """Persists one budget as a document + its embedded chunks."""

    def __init__(
        self,
        chunker: JSONStructuralChunker,
        embedder: OpenAIEmbedder,
        session_factory: async_sessionmaker,
        store: ChunkStore,
    ) -> None:
        self._chunker = chunker
        self._embedder = embedder
        self._session_factory = session_factory
        self._store = store

    async def ingest(
        self, *, source_path: str, document_type: str, budget: Budget
    ) -> IngestResponse:
        started = time.perf_counter()

        # session.begin() commits on normal exit and rolls back on any exception.
        async with self._session_factory() as session, session.begin():
            # 1. Duplicate guard. App-level check-then-insert: not race-proof
            #    under concurrent identical ingests, fine at teaching scale.
            existing_id = await self._store.find_document_id(session, source_path)
            if existing_id is not None:
                raise DuplicateDocumentError(existing_id)

            # 2. Document row (flush → id, still uncommitted).
            document = await self._store.create_document(
                session,
                source_path=source_path,
                document_type=document_type,
                doc_metadata={
                    "budget_id": budget.budget_id,
                    "client_sector": budget.client_metadata.sector,
                    "main_technology": budget.main_technology,
                    "year": budget.year,
                },
            )

            # 3. Structural chunking (one chunk per budget component).
            chunks = self._chunker.chunk([budget])

            # 4. Batch embedding: one embeddings.create per ≤100-chunk batch.
            #    The OpenAI client is sync → run it in a thread so the event
            #    loop keeps serving. If it raises, the transaction rolls back.
            embedded = await asyncio.to_thread(self._embedder.embed_many, chunks)

            # 5. All chunk rows at once.
            self._store.add_chunks(
                session, document_id=document.id, embedded_chunks=embedded
            )
            # 6. Commit on scope exit.

        response = IngestResponse(
            document_id=document.id,
            chunks_created=len(embedded),
            embedding_dimension=len(embedded[0].embedding) if embedded else 0,
            ingestion_time_ms=int((time.perf_counter() - started) * 1000),
        )
        log.info("embeddings_ingest_persisted", source_path=source_path, **response.model_dump())
        return response
