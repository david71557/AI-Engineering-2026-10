"""Alembic migration environment for the persistence layer (Sessions 6 + 8).

The DB URL is read from ``app.config.Settings`` (i.e. the ``DATABASE_URL``
environment variable / .env, not alembic.ini) so the container, the dev host
and CI all use the same source of truth. Migrations are discovered by importing
the model modules: every SQLAlchemy model registered against ``Base.metadata``
becomes visible to Alembic's autogenerate.

Migrations run on the sync psycopg driver (as in estimator8): Alembic does not
need async, and the Session 6 repositories already use psycopg. The Session 8
store gets its asyncpg URL derived from the same ``DATABASE_URL`` in code.
"""
from __future__ import annotations

from logging.config import fileConfig

from alembic import context
from pgvector.sqlalchemy import Vector
from sqlalchemy import engine_from_config, pool
from sqlalchemy.dialects.postgresql.base import ischema_names

from app.config import get_settings
from app.persistence.models import Base  # noqa: F401 — ensure models are imported
import app.embedding_pipeline.store.models  # noqa: F401,E402 — register S8 tables on Base.metadata

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

config.set_main_option("sqlalchemy.url", get_settings().DATABASE_URL)

# Teach reflection about the ``vector`` column type. Without this,
# ``alembic check`` / autogenerate against a DB that already has vector
# columns cannot map them back and produces inconsistent diffs. Registered at
# module level on the postgresql dialect, so it applies to both the offline and
# the online path (the guide's ``connection.dialect.ischema_names`` points at
# this same dict).
ischema_names["vector"] = Vector

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    """Generate SQL without a live connection — used by ``alembic upgrade --sql``."""
    context.configure(
        url=config.get_main_option("sqlalchemy.url"),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Apply migrations against a live database connection."""
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
