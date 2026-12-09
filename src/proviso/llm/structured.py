"""Structured Pydantic output helpers preserving retries, fallbacks, and PII hygiene."""

from collections.abc import Mapping, Sequence
from typing import Any, NoReturn, cast

from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable, RunnableConfig, RunnableWithFallbacks
from langchain_core.runnables.retry import RunnableRetry
from pydantic import BaseModel, ValidationError

from proviso.errors import BudgetExceededError, ConfigError, LLMError
from proviso.llm.factory import ChatRunnable
from proviso.llm.stub import StubChatModel
from proviso.observability import get_logger

_log = get_logger(__name__)


def _detect_provider_and_model(runnable: Runnable[Any, Any]) -> tuple[str, str]:
    """Extract ``(provider, model_name)`` from a chat model or wrapped runnable."""
    if isinstance(runnable, RunnableWithFallbacks):
        return _detect_provider_and_model(runnable.runnable)
    if isinstance(runnable, RunnableRetry):
        return _detect_provider_and_model(runnable.bound)
    if isinstance(runnable, BaseChatModel):
        meta = runnable.metadata or {}
        provider = meta.get("provider")
        model = meta.get("model")
        if isinstance(provider, str) and provider:
            resolved_provider = provider
        elif isinstance(runnable, StubChatModel):
            resolved_provider = runnable.provider_name
        else:
            cls_name = type(runnable).__name__.lower()
            if "openrouter" in cls_name:
                resolved_provider = "openrouter"
            elif "google" in cls_name:
                resolved_provider = "google"
            else:
                resolved_provider = "llm"

        if isinstance(model, str) and model:
            resolved_model = model
        else:
            raw_model = getattr(runnable, "model", None) or getattr(runnable, "model_name", None)
            resolved_model = str(raw_model) if raw_model is not None else type(runnable).__name__
        return resolved_provider, resolved_model
    return "llm", type(runnable).__name__


def _build_structured_runnable[T: BaseModel](
    model: Runnable[Any, Any],
    schema: type[T],
) -> Runnable[LanguageModelInput, Any]:
    """Apply ``with_structured_output(schema, include_raw=True)`` preserving wrappers."""
    if isinstance(model, RunnableWithFallbacks):
        primary_structured = _build_structured_runnable(model.runnable, schema)
        fallback_structured = [_build_structured_runnable(fb, schema) for fb in model.fallbacks]
        return primary_structured.with_fallbacks(
            fallback_structured,
            exceptions_to_handle=model.exceptions_to_handle,
        )

    if isinstance(model, RunnableRetry):
        inner = _build_structured_runnable(model.bound, schema)
        return inner.with_retry(
            retry_if_exception_type=model.retry_exception_types,
            wait_exponential_jitter=model.wait_exponential_jitter,
            exponential_jitter_params=model.exponential_jitter_params,
            stop_after_attempt=model.max_attempt_number,
        )

    if isinstance(model, BaseChatModel):
        provider, _ = _detect_provider_and_model(model)
        if isinstance(model, StubChatModel):
            return model.with_structured_output(schema, include_raw=True)
        if provider == "google":
            return model.with_structured_output(schema, method="json_schema", include_raw=True)
        if provider == "openrouter":
            return model.with_structured_output(schema, method="function_calling", include_raw=True)
        return model.with_structured_output(schema, include_raw=True)

    msg = f"Expected a chat model or runnable wrapper, got {type(model).__name__}."
    raise ConfigError(msg)


def _extract_validated_result[T: BaseModel](
    raw_result: object,
    *,
    schema: type[T],
    provider: str,
    model_name: str,
) -> T:
    """Validate the ``include_raw=True`` payload and convert failures into ``LLMError``."""
    if isinstance(raw_result, schema):
        return raw_result

    if not isinstance(raw_result, Mapping):
        error_type = type(raw_result).__name__
        _log.warning(
            "llm.structured_output_invalid_envelope",
            schema=schema.__name__,
            provider=provider,
            model=model_name,
            error_type=error_type,
        )
        raise LLMError(
            f"Structured output for {schema.__name__} returned unexpected type {error_type}.",
            service=provider,
            details={"schema": schema.__name__, "model": model_name, "error_type": error_type},
        )

    result_map = cast(Mapping[str, object], raw_result)
    parsing_error = result_map.get("parsing_error")
    if isinstance(parsing_error, BaseException):
        error_type = type(parsing_error).__name__
        _log.warning(
            "llm.structured_output_parse_failed",
            schema=schema.__name__,
            provider=provider,
            model=model_name,
            error_type=error_type,
        )
        raise LLMError(
            f"Failed to parse structured output for {schema.__name__} ({error_type}).",
            service=provider,
            details={"schema": schema.__name__, "model": model_name, "error_type": error_type},
        ) from parsing_error

    parsed = result_map.get("parsed")
    if isinstance(parsed, schema):
        return parsed

    try:
        return schema.model_validate(parsed)
    except ValidationError as exc:
        error_type = type(exc).__name__
        _log.warning(
            "llm.structured_output_validation_failed",
            schema=schema.__name__,
            provider=provider,
            model=model_name,
            error_type=error_type,
        )
        raise LLMError(
            f"Structured output for {schema.__name__} failed Pydantic validation.",
            service=provider,
            details={"schema": schema.__name__, "model": model_name, "error_type": error_type},
        ) from exc


def _raise_invoke_error(
    exc: Exception,
    *,
    schema: type[BaseModel],
    provider: str,
    model_name: str,
) -> NoReturn:
    """Log metadata only (never raw claim text) and wrap ``exc`` in ``LLMError``."""
    error_type = type(exc).__name__
    is_validation = isinstance(exc, ValidationError)
    event = (
        "llm.structured_output_validation_failed"
        if is_validation
        else "llm.structured_output_invoke_failed"
    )
    msg = (
        f"Structured output for {schema.__name__} failed validation."
        if is_validation
        else f"Structured LLM call for {schema.__name__} failed ({error_type})."
    )
    _log.warning(
        event,
        schema=schema.__name__,
        provider=provider,
        model=model_name,
        error_type=error_type,
    )
    raise LLMError(
        msg,
        service=provider,
        details={"schema": schema.__name__, "model": model_name, "error_type": error_type},
    ) from exc


async def invoke_structured[T: BaseModel](
    model: ChatRunnable,
    schema: type[T],
    messages: Sequence[BaseMessage],
    *,
    config: RunnableConfig | None = None,
) -> T:
    """Invoke ``model`` asynchronously and return a validated ``schema`` instance."""
    provider, model_name = _detect_provider_and_model(model)
    structured = _build_structured_runnable(model, schema)
    try:
        raw_result: object = await structured.ainvoke(list(messages), config=config)
    except (BudgetExceededError, ConfigError, LLMError):
        raise
    except Exception as exc:
        _raise_invoke_error(exc, schema=schema, provider=provider, model_name=model_name)

    return _extract_validated_result(
        raw_result,
        schema=schema,
        provider=provider,
        model_name=model_name,
    )


def invoke_structured_sync[T: BaseModel](
    model: ChatRunnable,
    schema: type[T],
    messages: Sequence[BaseMessage],
    *,
    config: RunnableConfig | None = None,
) -> T:
    """Synchronous twin of ``invoke_structured`` for CLI scripts and sync tests."""
    provider, model_name = _detect_provider_and_model(model)
    structured = _build_structured_runnable(model, schema)
    try:
        raw_result: object = structured.invoke(list(messages), config=config)
    except (BudgetExceededError, ConfigError, LLMError):
        raise
    except Exception as exc:
        _raise_invoke_error(exc, schema=schema, provider=provider, model_name=model_name)

    return _extract_validated_result(
        raw_result,
        schema=schema,
        provider=provider,
        model_name=model_name,
    )
