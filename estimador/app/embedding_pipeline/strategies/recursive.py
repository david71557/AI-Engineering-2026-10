"""Recursive character chunker — the reasonable default.

Splits each serialized budget on a hierarchy of natural separators
(paragraph → line → sentence → word), only descending to a finer separator when
a piece is still too big. Token-sized via tiktoken so the budget is comparable
to the other strategies. Recent benchmarks repeatedly place it among the best
low-cost options.
"""

from __future__ import annotations

import time

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.embedding_pipeline.base import Chunker, count_tokens, emit_chunking_done
from app.embedding_pipeline.chunker import budget_metadata, serialize_budget
from app.embedding_pipeline.schemas import Budget, Chunk

CHUNK_SIZE_TOKENS = 512
OVERLAP_TOKENS = 80
# From coarse to fine: prefer breaking on blank lines, then lines, then
# sentence ends, then spaces, and only as a last resort mid-token.
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


class RecursiveChunker(Chunker):
    strategy_name = "recursive"

    def __init__(
        self, chunk_size_tokens: int = CHUNK_SIZE_TOKENS, overlap_tokens: int = OVERLAP_TOKENS
    ) -> None:
        self._splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name="cl100k_base",
            chunk_size=chunk_size_tokens,
            chunk_overlap=overlap_tokens,
            separators=SEPARATORS,
        )

    def chunk(self, budgets: list[Budget]) -> list[Chunk]:
        t0 = time.perf_counter()
        chunks: list[Chunk] = []
        for budget in budgets:
            pieces = [p for p in self._splitter.split_text(serialize_budget(budget)) if p.strip()]
            for i, piece in enumerate(pieces):
                chunks.append(
                    Chunk(
                        chunk_id=f"{budget.budget_id}::r{i}",
                        text=piece,
                        metadata={**budget_metadata(budget), "part": i},
                        token_count=count_tokens(piece),
                    )
                )
        self.last_extra_api_calls = 0
        self.last_extra_cost_usd = 0.0
        emit_chunking_done(
            strategy=self.strategy_name,
            chunks=chunks,
            n_input_documents=len(budgets),
            latency_ms=(time.perf_counter() - t0) * 1000,
        )
        return chunks
