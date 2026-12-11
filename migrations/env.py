"""Alembic async migration environment for Proviso."""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import create_async_engine

from proviso.config import get_settings
from proviso.store.db import require_postgres_dsn, run_async
from proviso.store.models import Base

config = context.config

if config.config_file_name is not None and config.attributes.get("configure_logger", True):
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _resolve_dsn() -> str:
    injected: object = config.attributes.get("dsn")
    if isinstance(injected, str) and injected.strip():
        return injected.strip()
    return require_postgres_dsn(get_settings())


def run_migrations_offline() -> None:
    """Run migrations in 'offline' SQL-script mode."""
    url = _resolve_dsn()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        compare_type=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    """Configure the Alembic context on *connection* and run pending migrations."""
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        compare_type=True,
    )

    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """Create a one-shot async engine with ``NullPool`` and run migrations."""
    connectable = create_async_engine(
        _resolve_dsn(),
        poolclass=pool.NullPool,
    )

    try:
        async with connectable.connect() as connection:
            await connection.run_sync(do_run_migrations)
    finally:
        await connectable.dispose()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode (supports injected connections and CLI runs)."""
    existing_connection: object = config.attributes.get("connection")
    if isinstance(existing_connection, Connection):
        do_run_migrations(existing_connection)
        return

    run_async(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
