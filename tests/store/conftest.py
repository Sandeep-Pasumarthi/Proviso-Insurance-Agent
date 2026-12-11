"""Testcontainers PostgreSQL 19 fixtures for integration tests."""

import os
from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine
from testcontainers.community.postgres import PostgresContainer

from proviso.store import get_sessionmaker, upgrade_database

POSTGRES_IMAGE = "postgres:19.0"
_TRUNCATE_SQL = text(
    "TRUNCATE TABLE ingestion_run, clause, source_document, policy_product RESTART IDENTITY CASCADE"
)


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
