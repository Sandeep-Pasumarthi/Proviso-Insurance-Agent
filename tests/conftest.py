"""Shared pytest fixtures for isolating environment state and settings caches."""

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from proviso.config import get_settings


@pytest.fixture(autouse=True)
def isolate_settings_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """Isolate tests from host PROVISO_* env vars, the repo .env file, and the LRU cache."""
    for key in list(os.environ):
        if key.startswith("PROVISO_"):
            monkeypatch.delenv(key, raising=False)

    monkeypatch.setenv("PROVISO_LLM__MODE", "stub")
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
