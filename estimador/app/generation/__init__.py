"""Generation layer (same layout as the ai-engineering-session_10 reference).

- ``rag/`` — retrieval-augmented generation: the Session 9 transcript →
  grounded-estimate pipeline and the Session 10 retrieval stage (hybrid search
  + cross-encoder reranking in ``rag/retrieval/``).

The CAG caches and the conversational/agentic code still live in their
original estimador packages (``app/cache``, ``app/services``, ``app/sessions``);
only the RAG pipeline follows the reference path.
"""
