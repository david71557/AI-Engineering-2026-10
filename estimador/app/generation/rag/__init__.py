"""RAG estimation pipeline (Sessions 9 and 10).

Session 9 closes the loop the project was missing: raw transcript →
query understanding (``query_reformulator``) → metadata-filtered retrieval →
augmentation (``context_assembler``) → grounded generation (``estimator``) →
citation/coherence validation (``validation``).

Session 10 layers two relevance techniques on the retrieval stage
(``retrieval/``): hybrid search (vector + full-text fused with RRF) and
cross-encoder reranking (recall wide, rerank to the top N), both switchable per
request, at runtime and via ``.env``, and measured with
``scripts/eval_retrieval_s10.py``.

The Session 8 ``app.embedding_pipeline`` package (chunking, embedding, the
pgvector ``ChunkStore``) is reused as-is; this package only adds on top of it.
"""
