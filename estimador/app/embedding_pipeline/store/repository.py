"""Async data-access layer for the vector store (Session 8).

The store never opens or commits sessions: the caller (``RagIngestService``)
owns the ``AsyncSession`` so a whole ingest — duplicate check, document row,
chunk rows — fits in ONE transaction. A failure anywhere rolls everything back
and leaves no orphan ``documents`` row.
"""

from __future__ import annotations

from sqlalchemy import Row, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.embedding_pipeline.schemas import EmbeddedChunk
from app.embedding_pipeline.store.models import ChunkRow, DocumentRow

# The structural chunker emits one chunk per budget component.
BUDGET_COMPONENT = "budget_component"


class ChunkStore:
    """Persistence over ``documents`` / ``chunks``."""

    async def find_document_id(self, session: AsyncSession, source_path: str) -> int | None:
        """Id of the document already ingested from ``source_path``, or ``None``.
        Backs the application-level 409 duplicate guard."""
        stmt = select(DocumentRow.id).where(DocumentRow.source_path == source_path)
        return (await session.execute(stmt)).scalar_one_or_none()

    async def create_document(
        self,
        session: AsyncSession,
        *,
        source_path: str,
        document_type: str,
        doc_metadata: dict,
    ) -> DocumentRow:
        """Insert the document row and flush to get its id. No commit."""
        document = DocumentRow(
            source_path=source_path,
            document_type=document_type,
            metadata_=doc_metadata,
        )
        session.add(document)
        await session.flush()  # assigns document.id without committing
        return document

    def add_chunks(
        self,
        session: AsyncSession,
        *,
        document_id: int,
        embedded_chunks: list[EmbeddedChunk],
    ) -> None:
        """Stage every chunk row with ``add_all``. No commit — the caller's
        transaction decides when (and whether) anything lands."""
        session.add_all(
            [
                ChunkRow(
                    document_id=document_id,
                    chunk_type=BUDGET_COMPONENT,
                    content=chunk.text,
                    embedding=chunk.embedding,
                    metadata_={"chunk_id": chunk.chunk_id, **chunk.metadata},
                )
                for chunk in embedded_chunks
            ]
        )

    async def search(
        self, session: AsyncSession, *, query_vector: list[float], k: int
    ) -> list[Row]:
        """k nearest chunks by cosine distance (``<=>``). No index yet →
        sequential scan, the baseline the live session measures HNSW against.

        Why cosine: OpenAI embeddings are normalized, so cosine and inner
        product rank identically; cosine matches the RAG literature AND the
        ``vector_cosine_ops`` operator class of the future HNSW index. An
        operator/opclass mismatch makes Postgres silently ignore the index.
        """
        distance = ChunkRow.embedding.cosine_distance(query_vector)
        stmt = (
            select(
                ChunkRow.id,
                ChunkRow.document_id,
                ChunkRow.chunk_type,
                ChunkRow.content,
                ChunkRow.metadata_,
                distance.label("distance"),
            )
            .order_by(distance)
            .limit(k)
        )
        return list((await session.execute(stmt)).all())
