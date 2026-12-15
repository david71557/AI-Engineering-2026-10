"""Session 10 — full-text search column on chunks (lexical branch of hybrid search).

Revision ID: 0003_session10_fts
Revises: 0002_session8_pgvector
Create Date: 2026-12-14 00:00:00

Adds a STORED generated ``content_tsv`` column derived from ``content`` plus a
GIN index, so the hybrid retriever can run a keyword (``ts_rank_cd``) branch
alongside the existing vector branch and fuse both with RRF.

Text-search configuration note: the exercise statement says the budgets are in
Spanish, but the corpus actually ingested into the vector store
(``data/budgets_sample.json``) is written in ENGLISH ("Faceted search", "Order
lifecycle", …); the Spanish JSON files under ``data/seed/budgets`` are Session 6
raw data and are never chunked or embedded. We therefore use the ``english``
configuration: its stemming and stop-word list are what actually lift lexical
recall on this corpus (``spanish`` would keep "payments" and "payment" as
different lexemes). Switching only changes the regconfig string in two places
(here and the ``plainto_tsquery`` call in the repository), both kept consistent
on purpose.

GENERATED ALWAYS … STORED: Postgres recomputes the tsvector on every
insert/update of ``content``, so there is no trigger to maintain and the lexical
index can never drift from the text it indexes. Existing rows are backfilled by
the ALTER itself.
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op

revision: str = "0003_session10_fts"
down_revision: Union[str, None] = "0002_session8_pgvector"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(
        "ALTER TABLE chunks ADD COLUMN content_tsv tsvector "
        "GENERATED ALWAYS AS (to_tsvector('english', content)) STORED"
    )
    op.create_index(
        "ix_chunks_content_tsv",
        "chunks",
        ["content_tsv"],
        postgresql_using="gin",
    )


def downgrade() -> None:
    op.drop_index("ix_chunks_content_tsv", table_name="chunks")
    op.drop_column("chunks", "content_tsv")
