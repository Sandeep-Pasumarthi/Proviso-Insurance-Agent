"""Opt-in SQLite LLM response cache built on ``langchain_core.caches.BaseCache``."""

import sqlite3
import threading
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

from langchain_core._api import LangChainBetaWarning
from langchain_core.caches import RETURN_VAL_TYPE, BaseCache
from langchain_core.globals import get_llm_cache, set_llm_cache
from langchain_core.load import Serializable, dumps, loads
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, Generation, GenerationChunk

from proviso.config import Settings

CACHE_HIT_FLAG = "cache_hit"

_ALLOWED_CACHE_OBJECTS: tuple[type[Serializable], ...] = (
    ChatGeneration,
    ChatGenerationChunk,
    Generation,
    GenerationChunk,
    AIMessage,
    AIMessageChunk,
)


def _mark_cache_hit(generations: Sequence[Generation]) -> list[Generation]:
    """Return copies of cached generations tagged so ``CostMeter`` charges $0."""
    marked: list[Generation] = []
    for gen in generations:
        updated_info: dict[str, Any] = {**(gen.generation_info or {}), CACHE_HIT_FLAG: True}
        marked.append(gen.model_copy(update={"generation_info": updated_info}))
    return marked


class SQLiteCache(BaseCache):
    """Thread-safe SQLite implementation of LangChain's ``BaseCache`` for evals."""

    def __init__(self, database_path: Path) -> None:
        self._path = database_path
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_cache (
                    prompt TEXT NOT NULL,
                    llm_string TEXT NOT NULL,
                    response TEXT NOT NULL,
                    PRIMARY KEY (prompt, llm_string)
                )
                """
            )
            self._conn.commit()

    @property
    def database_path(self) -> Path:
        """Filesystem path of the backing SQLite database."""
        return self._path

    def lookup(self, prompt: str, llm_string: str) -> list[Generation] | None:
        """Return cached generations for ``(prompt, llm_string)``, or ``None`` on miss."""
        with self._lock:
            cursor = self._conn.execute(
                "SELECT response FROM llm_cache WHERE prompt = ? AND llm_string = ?",
                (prompt, llm_string),
            )
            row = cursor.fetchone()
        if row is None:
            return None

        # langchain_core.load.loads is decorated with @beta in 1.9.2 and emits
        # LangChainBetaWarning on every cache hit; silence it narrowly here.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", LangChainBetaWarning)
            loaded: object = loads(str(row[0]), allowed_objects=_ALLOWED_CACHE_OBJECTS)
        if not isinstance(loaded, list):
            return None
        generations = [item for item in cast(list[object], loaded) if isinstance(item, Generation)]
        if not generations:
            return None
        return _mark_cache_hit(generations)

    def update(self, prompt: str, llm_string: str, return_val: RETURN_VAL_TYPE) -> None:
        """Persist ``return_val`` for ``(prompt, llm_string)``."""
        serialized = dumps(list(return_val))
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO llm_cache (prompt, llm_string, response)
                VALUES (?, ?, ?)
                """,
                (prompt, llm_string, serialized),
            )
            self._conn.commit()

    def clear(self, **kwargs: Any) -> None:
        """Delete all cached LLM entries."""
        del kwargs
        with self._lock:
            self._conn.execute("DELETE FROM llm_cache")
            self._conn.commit()

    def close(self) -> None:
        """Close the underlying SQLite connection (important on Windows for file cleanup)."""
        with self._lock:
            self._conn.close()


def enable_llm_cache(path: Path) -> SQLiteCache:
    """Activate a process-wide SQLite LLM response cache at ``path``."""
    disable_llm_cache()
    cache = SQLiteCache(path)
    set_llm_cache(cache)
    return cache


def disable_llm_cache() -> None:
    """Deactivate any active global LLM cache and close its SQLite connection."""
    current = get_llm_cache()
    set_llm_cache(None)
    if isinstance(current, SQLiteCache):
        current.close()


def configure_llm_cache(settings: Settings) -> SQLiteCache | None:
    """Enable or disable the global LLM cache according to ``settings.llm.cache``."""
    if settings.llm.cache == "sqlite":
        return enable_llm_cache(settings.llm.cache_path)
    disable_llm_cache()
    return None
