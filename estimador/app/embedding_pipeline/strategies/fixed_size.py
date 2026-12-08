"""Fixed-size chunker — the degenerate baseline.

Serializes each component to text and slides a fixed token window over it with
overlap. It ignores every natural boundary (sentence, component, JSON
structure), so windows routinely cut through the middle of a word. Useful only
as the floor to compare every smarter strategy against.
"""

from __future__ import annotations

import time

import tiktoken

from app.embedding_pipeline.base import EMBEDDING_MODEL, Chunker, emit_chunking_done
from app.embedding_pipeline.chunker import component_metadata, render_component_text
from app.embedding_pipeline.schemas import Budget, Chunk

# Window geometry, in tokens. Clearly labeled module constants — the only knobs.
CHUNK_SIZE_TOKENS = 512
OVERLAP_TOKENS = 80

_ENCODING = tiktoken.encoding_for_model(EMBEDDING_MODEL)


class FixedSizeChunker(Chunker):
    strategy_name = "fixed_size"

    def __init__(
        self, chunk_size_tokens: int = CHUNK_SIZE_TOKENS, overlap_tokens: int = OVERLAP_TOKENS
    ) -> None:
        if not 0 <= overlap_tokens < chunk_size_tokens:
            raise ValueError("overlap_tokens must be >= 0 and < chunk_size_tokens")
        self._size = chunk_size_tokens
        self._overlap = overlap_tokens

    def chunk(self, budgets: list[Budget]) -> list[Chunk]:
        t0 = time.perf_counter()
        step = self._size - self._overlap
        chunks: list[Chunk] = []
        for budget in budgets:
            for component in budget.components:
                tokens = _ENCODING.encode(render_component_text(budget, component))
                part = 0
                start = 0
                while start < len(tokens):
                    window = tokens[start : start + self._size]
                    chunks.append(
                        Chunk(
                            chunk_id=f"{budget.budget_id}::{component.component_id}::p{part}",
                            text=_ENCODING.decode(window),
                            metadata={**component_metadata(budget, component), "part": part},
                            token_count=len(window),
                        )
                    )
                    part += 1
                    if start + self._size >= len(tokens):
                        break
                    start += step
        self.last_extra_api_calls = 0
        self.last_extra_cost_usd = 0.0
        emit_chunking_done(
            strategy=self.strategy_name,
            chunks=chunks,
            n_input_documents=len(budgets),
            latency_ms=(time.perf_counter() - t0) * 1000,
        )
        return chunks
