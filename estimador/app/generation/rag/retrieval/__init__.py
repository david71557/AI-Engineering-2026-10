"""Session 10 — hybrid search + cross-encoder reranking.

* ``fusion`` — Reciprocal Rank Fusion of the vector and lexical rankings.
* ``reranker`` — a cross-encoder that recovers precision after a wide recall.
* ``pipeline`` — the ``retrieve()`` entrypoint composing both behind the
  ``search_mode`` (vector/hybrid) and ``rerank`` (on/off) switches.
"""
