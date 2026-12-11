"""Shared pytest fixtures and asyncio event-loop configuration."""

import asyncio
import os
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from proviso.config import get_settings
from proviso.store.db import make_event_loop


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
    if request.node.get_closest_marker("live") is not None:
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
