"""Langfuse client lifecycle and LangChain callback integration."""

import threading

from langchain_core.callbacks import BaseCallbackHandler
from langfuse import Langfuse
from langfuse.langchain import CallbackHandler
from pydantic import SecretStr

from proviso import __version__
from proviso.config.settings import Settings
from proviso.observability.logging import get_logger

_log = get_logger(__name__)
_lock = threading.Lock()
_client: Langfuse | None = None
_active_public_key: str | None = None
_initialized: bool = False


def _extract_secret(value: SecretStr | None) -> str | None:
    if value is None:
        return None
    stripped = value.get_secret_value().strip()
    return stripped or None


def _is_placeholder_key(value: str) -> bool:
    lowered = value.lower()
    return lowered.startswith(("pk-lf-replace", "sk-lf-replace")) or "replace-me" in lowered


def get_langfuse(settings: Settings) -> Langfuse | None:
    """Return the cached process-wide Langfuse client, or ``None`` if disabled.

    Tracing stays enabled in ``stub`` LLM mode when real keys are configured,
    and disables itself cleanly when keys are absent or still set to
    ``.env.example`` placeholders.
    """
    global _active_public_key, _client, _initialized

    with _lock:
        if _initialized:
            return _client

        public_key = _extract_secret(settings.langfuse.public_key)
        secret_key = _extract_secret(settings.langfuse.secret_key)
        if public_key is None or secret_key is None:
            _log.info("langfuse disabled: no keys")
            _client = None
            _active_public_key = None
            _initialized = True
            return None

        if _is_placeholder_key(public_key) or _is_placeholder_key(secret_key):
            _log.warning(
                "langfuse disabled: placeholder keys detected",
                hint="Replace placeholder values in .env with real Langfuse Cloud keys.",
            )
            _client = None
            _active_public_key = None
            _initialized = True
            return None

        base_url = str(settings.langfuse.host).rstrip("/")
        _client = Langfuse(
            public_key=public_key,
            secret_key=secret_key,
            base_url=base_url,
            environment=settings.app.env,
            release=__version__,
        )
        _active_public_key = public_key
        _initialized = True
        return _client


def get_langchain_callbacks(settings: Settings) -> list[BaseCallbackHandler]:
    """Return LangChain callbacks for tracing (``[]`` when tracing is off)."""
    client = get_langfuse(settings)
    if client is None:
        return []
    handler: BaseCallbackHandler = CallbackHandler(public_key=_active_public_key)
    return [handler]


def shutdown_tracing() -> None:
    """Flush and shut down the cached Langfuse client if one exists.

    Safe to call when tracing is disabled or when the network is unreachable.
    """
    global _active_public_key, _client, _initialized

    with _lock:
        client = _client
        _client = None
        _active_public_key = None
        _initialized = False

    if client is None:
        return

    try:
        client.flush()
        client.shutdown()
    except Exception:
        _log.warning("langfuse.shutdown_failed", exc_info=True)


def reset_tracing_cache() -> None:
    """Clear the cached Langfuse state without flushing (for unit tests)."""
    global _active_public_key, _client, _initialized

    with _lock:
        _client = None
        _active_public_key = None
        _initialized = False
