"""Vector store (Session 8) — PostgreSQL + pgvector persistence of embedded chunks.

``models`` holds the ORM mapping of the ``documents`` / ``chunks`` tables
created by migration ``0002_session8_pgvector``; ``repository`` holds
``ChunkStore``, the async data-access layer (it never commits — the caller
owns the transaction).
"""
