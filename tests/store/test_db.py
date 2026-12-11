"""Unit tests for async engine caching, DSN safety, and Windows loop helper."""

import asyncio
import sys
from pathlib import Path

import pytest

from proviso.config import load_settings
from proviso.errors import ConfigError
from proviso.store import (
    dispose_engine,
    find_alembic_ini,
    get_engine,
    make_event_loop,
    require_postgres_dsn,
    run_async,
    safe_dsn_summary,
)


def test_missing_dsn_raises_config_error_naming_env_var() -> None:
    settings = load_settings(_env_file=None)

    with pytest.raises(ConfigError) as exc_info:
        get_engine(settings)

    assert "PROVISO_POSTGRES__DSN" in str(exc_info.value)


def test_blank_dsn_raises_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROVISO_POSTGRES__DSN", "   ")
    settings = load_settings(_env_file=None)

    with pytest.raises(ConfigError) as exc_info:
        require_postgres_dsn(settings)

    assert "PROVISO_POSTGRES__DSN" in str(exc_info.value)


def test_safe_dsn_summary_strips_credentials() -> None:
    dsn = "postgresql+psycopg://proviso:supersecretval@db.internal:5433/claims"

    summary = safe_dsn_summary(dsn)

    assert summary == {
        "driver": "postgresql+psycopg",
        "host": "db.internal",
        "port": 5433,
        "database": "claims",
    }
    assert "supersecretval" not in repr(summary)
    assert "proviso" not in repr(summary)


async def test_get_engine_caches_per_dsn_and_disposes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dsn_a = "postgresql+psycopg://proviso:val_a@localhost:5432/db_a"
    dsn_b = "postgresql+psycopg://proviso:val_b@localhost:5432/db_b"

    monkeypatch.setenv("PROVISO_POSTGRES__DSN", dsn_a)
    settings_a = load_settings(_env_file=None)
    engine_a1 = get_engine(settings_a)
    engine_a2 = get_engine(settings_a)
    assert engine_a1 is engine_a2

    monkeypatch.setenv("PROVISO_POSTGRES__DSN", dsn_b)
    settings_b = load_settings(_env_file=None)
    engine_b = get_engine(settings_b)
    assert engine_b is not engine_a1

    await dispose_engine(dsn_a)
    engine_a3 = get_engine(settings_a)
    assert engine_a3 is not engine_a1

    await dispose_engine()


def test_make_event_loop_returns_selector_on_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    loop = make_event_loop()
    try:
        assert isinstance(loop, asyncio.SelectorEventLoop)
    finally:
        loop.close()


def test_run_async_executes_coroutine() -> None:
    async def _double(x: int) -> int:
        return x * 2

    assert run_async(_double(21)) == 42


def test_find_alembic_ini_resolves_repo_root_and_rejects_missing(tmp_path: Path) -> None:
    ini = find_alembic_ini()
    assert ini.name == "alembic.ini"
    assert ini.is_file()

    with pytest.raises(ConfigError):
        find_alembic_ini(tmp_path / "does-not-exist.ini")
