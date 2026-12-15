"""Async data-access layer for the vector store (Session 8).

The store never opens or commits sessions: the caller (``RagIngestService``)
owns the ``AsyncSession`` so a whole ingest — duplicate check, document row,
chunk rows — fits in ONE transaction. A failure anywhere rolls everything back
and leaves no orphan ``documents`` row.
"""

from __future__ import annotations

from sqlalchemy import Integer, Row, Text, cast, func, select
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

    # --- Session 9: metadata-filtered k-NN with a relevance threshold --------

    async def search_filtered(
        self,
        session: AsyncSession,
        *,
        query_vector: list[float],
        top_k: int = 10,
        distance_threshold: float = 0.6,
        sectors: list[str] | None = None,
        project_year_min: int | None = None,
        project_year_max: int | None = None,
        chunk_types: list[str] | None = None,
    ) -> tuple[list[Row], int]:
        """k-NN search with structural pre-filtering and a relevance threshold.

        Structural filters (sector / project year / chunk type) narrow the
        candidate space BEFORE the vector ranking — sector and year live in the
        chunk JSONB (``client_sector``, ``year``), chunk type in its own column.
        A ``None`` filter does not apply. The distance threshold then drops
        chunks that are not actually close (no "confidently retrieving garbage").

        Returns ``(rows, candidates_evaluated)``: the top-k rows under the
        threshold (ascending distance) and how many chunks matched the
        structural filters before the threshold/limit were applied.
        """
        structural_filters = self._structural_filters(
            sectors=sectors,
            project_year_min=project_year_min,
            project_year_max=project_year_max,
            chunk_types=chunk_types,
        )
        distance = ChunkRow.embedding.cosine_distance(query_vector)

        count_stmt = select(func.count()).select_from(ChunkRow).where(*structural_filters)
        candidates_evaluated = int((await session.execute(count_stmt)).scalar_one())

        stmt = (
            select(
                ChunkRow.id,
                ChunkRow.document_id,
                ChunkRow.chunk_type,
                ChunkRow.content,
                ChunkRow.metadata_,
                distance.label("distance"),
            )
            .where(*structural_filters)
            .where(distance <= distance_threshold)
            .order_by(distance)
            .limit(top_k)
        )
        rows = list((await session.execute(stmt)).all())
        return rows, candidates_evaluated

    # --- Session 10: lexical (full-text) branch of hybrid search -------------

    async def search_lexical(
        self,
        session: AsyncSession,
        *,
        query_text: str,
        top_k: int = 50,
        sectors: list[str] | None = None,
        project_year_min: int | None = None,
        project_year_max: int | None = None,
        chunk_types: list[str] | None = None,
    ) -> list[Row]:
        """Keyword ranking over the generated ``content_tsv`` column.

        ``plainto_tsquery`` normalises the query (stemming, stop-words dropped)
        but joins its lexemes with AND (``&``). A project description has 10+
        lexemes and no single budget component contains all of them, so the AND
        query matched ZERO chunks on every golden query and hybrid search
        silently degraded to pure vector search. We therefore rewrite the ``&``
        into ``|`` (OR): a chunk matches if it shares ANY lexeme with the query,
        and ``ts_rank_cd`` (cover density) ranks chunks with more, closer
        matches higher — higher is better, the opposite of vector distance.
        (Deliberate deviation from the ai-engineering-session_10 reference,
        which keeps the AND query and has the same zero-hit behaviour.)

        The ``english`` config MUST match the generated column's config
        (migration 0003) or matching silently changes and the GIN index is
        bypassed. Structural filters mirror ``search_filtered`` so both branches
        see the same candidate space. Ordered by rank DESC, capped at ``top_k``.
        """
        and_query = cast(func.plainto_tsquery("english", query_text), Text)
        tsquery = func.to_tsquery("english", func.replace(and_query, "&", "|"))
        rank = func.ts_rank_cd(ChunkRow.content_tsv, tsquery)
        structural_filters = self._structural_filters(
            sectors=sectors,
            project_year_min=project_year_min,
            project_year_max=project_year_max,
            chunk_types=chunk_types,
        )
        stmt = (
            select(
                ChunkRow.id,
                ChunkRow.document_id,
                ChunkRow.chunk_type,
                ChunkRow.content,
                ChunkRow.metadata_,
                rank.label("rank"),
            )
            .where(ChunkRow.content_tsv.op("@@")(tsquery))
            .where(*structural_filters)
            .order_by(rank.desc())
            .limit(top_k)
        )
        return list((await session.execute(stmt)).all())

    @staticmethod
    def _structural_filters(
        *,
        sectors: list[str] | None,
        project_year_min: int | None,
        project_year_max: int | None,
        chunk_types: list[str] | None,
    ) -> list:
        """Shared predicates for the filtered and lexical searches."""
        sector_col = ChunkRow.metadata_["client_sector"].astext
        year_col = cast(ChunkRow.metadata_["year"].astext, Integer)

        filters = []
        if sectors:
            filters.append(sector_col.in_(sectors))
        if project_year_min is not None:
            filters.append(year_col >= project_year_min)
        if project_year_max is not None:
            filters.append(year_col <= project_year_max)
        if chunk_types:
            filters.append(ChunkRow.chunk_type.in_(chunk_types))
        return filters
