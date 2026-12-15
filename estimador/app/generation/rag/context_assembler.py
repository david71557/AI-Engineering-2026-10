"""Augmentation: assemble retrieved chunks into a delimited context block.

Two anti-patterns this module avoids:

* ``"\\n\\n".join(chunk.content ...)`` — the model cannot tell where one source
  ends and the next begins, nor which id to cite. Each chunk is wrapped in a
  ``<source>`` element carrying its id and metadata.
* Splitting a chunk mid-way when the context overflows.
  :func:`truncate_to_token_budget` drops whole chunks from the tail (least
  relevant first).
"""

from __future__ import annotations

from app.generation.rag.schemas import RetrievedChunk


def _wrap_chunk(chunk: RetrievedChunk) -> str:
    """Render a single chunk as a self-describing ``<source>`` XML element."""
    return (
        f'<source id="{chunk.id}" sector="{chunk.sector}" '
        f'project_year="{chunk.project_year}" chunk_type="{chunk.chunk_type}" '
        f'distance="{chunk.distance:.4f}">\n'
        f"{chunk.content}\n"
        f"</source>"
    )


def build_context_block(chunks: list[RetrievedChunk]) -> str:
    """Concatenate one ``<source>`` element per chunk, most relevant first."""
    return "\n".join(_wrap_chunk(chunk) for chunk in chunks)


def truncate_to_token_budget(
    chunks: list[RetrievedChunk],
    max_context_tokens: int,
    encoder,
) -> list[RetrievedChunk]:
    """Keep as many leading chunks as fit within ``max_context_tokens``.

    Tokens are counted over the chunk ALREADY wrapped in its ``<source>`` XML —
    the delimiters are real tokens the model sees. The first chunk that would
    overflow stops the loop; no chunk is ever split.
    """
    kept: list[RetrievedChunk] = []
    used = 0
    for chunk in chunks:
        cost = len(encoder.encode(_wrap_chunk(chunk)))
        if used + cost > max_context_tokens:
            break
        kept.append(chunk)
        used += cost
    return kept
