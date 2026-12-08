"""SQLAlchemy engines, session factories and per-request session helpers.

Two stacks coexist on purpose:

* **Sync (psycopg)** — the Session 6 ingestion paths. They are not on the hot
  user request path (BackgroundTasks / one-shot admin operations), so we trade
  async ergonomics for simplicity.
* **Async (asyncpg)** — the Session 8 vector store (``POST /embeddings/ingest``).
  That endpoint IS on the request path, so it never blocks the event loop on
  Postgres I/O.

Both engines read the same ``Settings.DATABASE_URL``; the async one swaps the
driver token, so a single env var configures the whole service.
"""
from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings


@lru_cache
def create_engine_from_settings() -> Engine:
    """Build the global engine from ``Settings.DATABASE_URL`` (singleton)."""
    return create_engine(
        get_settings().DATABASE_URL,
        pool_pre_ping=True,
        future=True,
    )


SessionLocal = sessionmaker(
    bind=create_engine_from_settings(),
    autoflush=False,
    autocommit=False,
    expire_on_commit=False,
    future=True,
)


def get_session() -> Iterator[Session]:
    """FastAPI dependency that yields a Session and closes it on exit."""
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


def _async_database_url() -> str:
    """Derive the asyncpg URL from ``Settings.DATABASE_URL``.

    The canonical URL uses the sync driver (``postgresql+psycopg://``) because
    Alembic and the Session 6 repositories run synchronously.
    """
    url = get_settings().DATABASE_URL
    if "+psycopg" in url:
        return url.replace("+psycopg", "+asyncpg")
    if url.startswith("postgresql://"):
        return url.replace("postgresql://", "postgresql+asyncpg://", 1)
    return url


@lru_cache
def create_async_engine_from_settings() -> AsyncEngine:
    """Build the global async engine for the vector store (singleton)."""
    return create_async_engine(_async_database_url(), pool_pre_ping=True)


@lru_cache
def get_async_session_factory() -> async_sessionmaker:
    """Session factory for the async stack. ``expire_on_commit=False`` so the
    freshly persisted document id stays readable after commit."""
    return async_sessionmaker(
        bind=create_async_engine_from_settings(),
        autoflush=False,
        expire_on_commit=False,
    )
