"""Structured logging configuration, context propagation, and secret redaction."""

import logging
import re
import sys
import uuid
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from typing import cast

import structlog
from pydantic import SecretStr
from structlog.typing import EventDict, Processor, WrappedLogger

from proviso.config.settings import Settings

_REDACTED_MASK = "**********"
# Match whole name segments separated by `_` or `-` so `input_tokens`,
# `output_tokens`, `max_tokens`, and `total_tokens` stay visible.
# Convention: token counts are always named `*_tokens`, never `token_*`.
_SENSITIVE_KEY_PATTERN = re.compile(
    r"(?:^|[_-])"
    r"(?:api_?key|key|secret|token|password|passwd|authorization|auth|cookie|dsn|credentials?)"
    r"(?:$|[_-])",
    re.IGNORECASE,
)
_NOISY_LOGGERS: tuple[str, ...] = (
    "httpx",
    "httpcore",
    "urllib3",
    "opentelemetry",
)

# Standard correlation keys bound into contextvars across Proviso:
#   - request_id: per CLI invocation or HTTP request
#   - run_id: per LangGraph claim-adjudication run
#   - claim_id: opaque claim identifier (never patient PII)
#   - user_id: authenticated handler identifier
ALLOWED_CONTEXT_KEYS: frozenset[str] = frozenset({"request_id", "run_id", "claim_id", "user_id"})


def _redact_mapping(mapping: Mapping[object, object]) -> dict[object, object]:
    redacted: dict[object, object] = {}
    for key, value in mapping.items():
        if isinstance(key, str) and _SENSITIVE_KEY_PATTERN.search(key):
            redacted[key] = _REDACTED_MASK
        else:
            redacted[key] = _redact_value(value)
    return redacted


def _redact_value(value: object) -> object:
    if isinstance(value, SecretStr):
        return _REDACTED_MASK
    if isinstance(value, Mapping):
        return _redact_mapping(cast(Mapping[object, object], value))
    if isinstance(value, list):
        return [_redact_value(item) for item in cast(list[object], value)]
    if isinstance(value, tuple):
        return tuple(_redact_value(item) for item in cast(tuple[object, ...], value))
    return value


def redact_secrets(
    _logger: WrappedLogger,
    _method_name: str,
    event_dict: EventDict,
) -> EventDict:
    """Mask sensitive keys and Pydantic SecretStr values recursively."""
    for key, value in list(event_dict.items()):
        if key == "exc_info":
            continue
        if _SENSITIVE_KEY_PATTERN.search(key):
            event_dict[key] = _REDACTED_MASK
        else:
            event_dict[key] = _redact_value(value)
    return event_dict


def configure_logging(settings: Settings) -> None:
    """Configure structlog and stdlib logging idempotently from ``Settings``.

    Logs always write to ``sys.stderr`` so CLI ``stdout`` remains clean.
    Output is human-readable console text when ``app.env == "local"`` and
    structured JSON in ``dev``, ``staging``, and ``prod``.
    """
    log_level = logging.getLevelNamesMapping()[settings.app.log_level]

    shared_processors: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        redact_secrets,
    ]
    foreign_pre_chain: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.ExtraAdder(),
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        redact_secrets,
    ]

    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=False,
    )

    if settings.app.env == "local":
        formatter_processors: list[Processor] = [
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.dev.ConsoleRenderer(colors=sys.stderr.isatty()),
        ]
    else:
        formatter_processors = [
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.processors.dict_tracebacks,
            structlog.processors.JSONRenderer(),
        ]

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=foreign_pre_chain,
        processors=formatter_processors,
    )

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(log_level)

    noisy_level = max(log_level, logging.WARNING)
    for logger_name in _NOISY_LOGGERS:
        logging.getLogger(logger_name).setLevel(noisy_level)


def bind_context(**kwargs: object) -> None:
    """Bind correlation IDs into the current execution context.

    Allowed keys are ``request_id``, ``run_id``, ``claim_id``, and ``user_id``.
    """
    structlog.contextvars.bind_contextvars(**kwargs)


def clear_context() -> None:
    """Clear all bound logging context variables for the current context."""
    structlog.contextvars.clear_contextvars()


@contextmanager
def log_context(**kwargs: object) -> Generator[None]:
    """Temporarily bind context variables and restore previous values on exit."""
    with structlog.contextvars.bound_contextvars(**kwargs):
        yield


def new_request_id() -> str:
    """Return a fresh opaque request identifier (UUID4 hex)."""
    return uuid.uuid4().hex


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Return a typed structlog logger backed by stdlib logging."""
    logger: structlog.stdlib.BoundLogger = (
        structlog.stdlib.get_logger(name) if name is not None else structlog.stdlib.get_logger()
    )
    return logger
