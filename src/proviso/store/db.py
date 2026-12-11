"""Async SQLAlchemy engine, session factory, transaction scope, and event-loop helper."""

import asyncio
import sys
from collections.abc import AsyncGenerator, Coroutine
from contextlib import asynccontextmanager
from typing import Any

from sqlalchemy.engine.url import make_url
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from proviso.config import Settings, get_settings
from proviso.errors import ConfigError
from proviso.observability import get_logger

log = get_logger(__name__)

type _EngineKey = tuple[str, int, int, float, bool]

_ENGINES: dict[_EngineKey, AsyncEngine] = {}


def make_event_loop() -> asyncio.AbstractEventLoop:
    """Return a psycopg-compatible asyncio event loop for the current platform.

    On Windows, Python defaults to ``ProactorEventLoop``, which psycopg 3's
    async mode rejects with ``psycopg.InterfaceError``. Returning
    ``asyncio.SelectorEventLoop()`` on ``win32`` avoids deprecated global
    event-loop policy mutation while keeping Linux/macOS on the default loop.
    """
    if sys.platform == "win32":
        return asyncio.SelectorEventLoop()
    return asyncio.new_event_loop()


def run_async[T](coro: Coroutine[Any, Any, T]) -> T:
    """Execute *coro* on a psycopg-compatible event loop."""
    return asyncio.run(coro, loop_factory=make_event_loop)


def require_postgres_dsn(settings: Settings | None = None) -> str:
    """Extract the PostgreSQL DSN from settings or raise ``ConfigError``.

    Validation happens lazily when a database connection is actually requested
    so offline commands (e.g. ``proviso version``, ``proviso llm ping`` in stub
    mode) continue working without Postgres configured.
    """
    resolved = settings if settings is not None else get_settings()
    secret = resolved.postgres.dsn
    if secret is None or not secret.get_secret_value().strip():
        msg = (
            "Missing required environment variable PROVISO_POSTGRES__DSN. "
            "Set it in your environment or .env file (for local Docker Compose: "
            "postgresql+psycopg://proviso:proviso@localhost:5432/proviso)."
        )
        raise ConfigError(msg)
    return secret.get_secret_value().strip()


def safe_dsn_summary(dsn: str) -> dict[str, object]:
    """Return non-sensitive connection fields (host, port, database) for logging.

    Never includes usernames, passwords, query strings, or the raw DSN.
    """
    url = make_url(dsn)
    return {
        "driver": url.drivername,
        "host": url.host,
        "port": url.port,
        "database": url.database,
    }


def _engine_key(settings: Settings, dsn: str) -> _EngineKey:
    pg = settings.postgres
    return (dsn, pg.pool_size, pg.max_overflow, pg.pool_timeout_s, pg.echo)


def get_engine(settings: Settings | None = None) -> AsyncEngine:
    """Return a cached ``AsyncEngine`` for the configured PostgreSQL DSN."""
    resolved = settings if settings is not None else get_settings()
    dsn = require_postgres_dsn(resolved)
    key = _engine_key(resolved, dsn)
    engine = _ENGINES.get(key)
    if engine is None:
        pg = resolved.postgres
        engine = create_async_engine(
            dsn,
            pool_size=pg.pool_size,
            max_overflow=pg.max_overflow,
            pool_timeout=pg.pool_timeout_s,
            pool_pre_ping=True,
            echo=pg.echo,
        )
        _ENGINES[key] = engine
        log.info(
            "db.engine_created",
            **safe_dsn_summary(dsn),
            pool_size=pg.pool_size,
            max_overflow=pg.max_overflow,
            pool_timeout_s=pg.pool_timeout_s,
        )
    return engine


def get_sessionmaker(
    settings: Settings | None = None,
    *,
    engine: AsyncEngine | None = None,
) -> async_sessionmaker[AsyncSession]:
    """Return an ``async_sessionmaker`` bound to *engine* or the cached engine."""
    bound_engine = engine if engine is not None else get_engine(settings)
    return async_sessionmaker(
        bind=bound_engine,
        class_=AsyncSession,
        autoflush=False,
        expire_on_commit=False,
    )


@asynccontextmanager
async def session_scope(
    settings: Settings | None = None,
    *,
    engine: AsyncEngine | None = None,
) -> AsyncGenerator[AsyncSession]:
    """Provide a transactional ``AsyncSession`` that commits or rolls back."""
    factory = get_sessionmaker(settings, engine=engine)
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except BaseException:
            await session.rollback()
            raise


async def dispose_engine(dsn: str | None = None) -> None:
    """Dispose cached ``AsyncEngine`` instances and clear them from the cache.

    When *dsn* is provided, only engines matching that DSN are disposed; when
    ``None``, every cached engine is disposed (used on graceful shutdown and
    in test teardown).
    """
    keys_to_remove = [key for key in _ENGINES if dsn is None or key[0] == dsn]
    for key in keys_to_remove:
        engine = _ENGINES.pop(key)
        await engine.dispose()
        log.info("db.engine_disposed", **safe_dsn_summary(key[0]))
