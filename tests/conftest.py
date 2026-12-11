"""Shared pytest fixtures, event-loop hook, and Testcontainers Postgres 19 fixtures."""

import asyncio
import os
from collections.abc import AsyncIterator, Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine

from proviso.config import get_settings
from proviso.store import get_sessionmaker, upgrade_database
from proviso.store.db import make_event_loop

POSTGRES_IMAGE = "postgres:19.0"
_TRUNCATE_SQL = text(
    "TRUNCATE TABLE ingestion_run, clause, source_document, policy_product RESTART IDENTITY CASCADE"
)


def pytest_asyncio_loop_factories(
    config: pytest.Config,
    item: pytest.Item,
) -> dict[str, Callable[[], asyncio.AbstractEventLoop]]:
    """Configure a psycopg-compatible event loop factory (SelectorEventLoop on Windows)."""
    del config, item
    return {"default": make_event_loop}


@pytest.fixture(autouse=True)
def isolate_settings_env(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Iterator[None]:
    """Isolate offline tests from host PROVISO_* env vars, repo .env, and LRU cache."""
    if request.node.get_closest_marker("live") is not None or (
        request.node.get_closest_marker("corpus") is not None
    ):
        get_settings.cache_clear()
        yield
        get_settings.cache_clear()
        return

    for key in list(os.environ):
        if key.startswith("PROVISO_"):
            monkeypatch.delenv(key, raising=False)

    monkeypatch.setenv("PROVISO_LLM__MODE", "stub")
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _check_docker_available() -> tuple[bool, str]:
    """Return ``(True, '')`` when Docker is reachable, else ``(False, reason)``."""
    try:
        from testcontainers.core.docker_client import DockerClient

        raw_client: Any = DockerClient().client
        raw_client.ping()
    except Exception as exc:
        return False, f"Docker daemon is not reachable ({type(exc).__name__}: {exc})"
    return True, ""


def _require_docker_enabled() -> bool:
    return os.environ.get("PROVISO_REQUIRE_DOCKER", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }


@pytest.fixture(scope="session")
def postgres_dsn() -> Iterator[str]:
    """Start a session-scoped Postgres 19 container, migrate to head, and yield its DSN."""
    available, reason = _check_docker_available()
    if not available:
        if _require_docker_enabled():
            pytest.fail(f"PROVISO_REQUIRE_DOCKER is set, but {reason}")
        pytest.skip(f"Skipping Postgres integration tests: {reason}")

    from testcontainers.community.postgres import PostgresContainer

    with PostgresContainer(POSTGRES_IMAGE, driver="psycopg") as container:
        dsn = container.get_connection_url()
        assert dsn.startswith("postgresql+psycopg://")
        upgrade_database(dsn, revision="head")
        yield dsn


@pytest_asyncio.fixture
async def db_engine(postgres_dsn: str) -> AsyncIterator[AsyncEngine]:
    """Provide a per-test ``AsyncEngine`` bound to the current test's event loop."""
    engine = create_async_engine(postgres_dsn, pool_pre_ping=True)
    async with engine.begin() as conn:
        await conn.execute(_TRUNCATE_SQL)
    try:
        yield engine
    finally:
        await engine.dispose()


@pytest_asyncio.fixture
async def db_session(db_engine: AsyncEngine) -> AsyncIterator[AsyncSession]:
    """Provide a fresh ``AsyncSession`` on an empty schema for each integration test."""
    factory = get_sessionmaker(engine=db_engine)
    async with factory() as session:
        yield session
