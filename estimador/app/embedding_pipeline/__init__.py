"""Session 7 — embedding pipeline.

Turns historical budget JSON into embedding vectors and compares chunking
strategies. Since Session 8, ``POST /embeddings/ingest`` persists one document
and its embedded chunks in pgvector (single transaction) and returns only ids
and ingest metrics.

Modules:

* ``schemas``    — Pydantic models: input budgets, chunks, embedded chunks, stats.
* ``base``       — ``Chunker`` ABC + shared ``count_tokens`` / ``chunking_done`` log.
* ``chunker``    — ``JSONStructuralChunker``: one component → one chunk, with a
  contextual header (project, sector, year, tech), plus the render helpers
  every other strategy reuses.
* ``strategies`` — the seven live-session strategies: fixed_size, recursive,
  sentence_window, semantic, propositional, contextual_retrieval, hierarchical.
* ``embedder``   — ``OpenAIEmbedder``: batched calls to ``text-embedding-3-small``
  with retry on rate limits, optional Matryoshka ``dimensions``, cost estimate.
* ``similarity`` — cosine similarity and percentiles, stdlib only.
* ``comparison`` — ``ChunkingComparator``: corpus stats + top-k per query.
* ``ingest_service`` — ``RagIngestService``: duplicate check → document row →
  chunk → batch embed → ``add_all`` chunks → commit, in one async session.
* ``store``      — ORM models (``documents``/``chunks``) and ``ChunkStore``.
* ``retriever``  — ``SemanticRetriever``: embeds the query (same model as
  ingest) and ranks chunks by cosine distance in SQL.
* ``router``     — ``POST /embeddings/ingest`` and ``POST /embeddings/compare``.
* ``search_router`` — ``POST /search``.

Deliberately no numpy / scikit-learn: cosine is computed by hand with the
standard library (see ``similarity.py`` and ``scripts/compare.py``).
"""
