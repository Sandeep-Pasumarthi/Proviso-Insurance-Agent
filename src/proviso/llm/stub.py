"""Deterministic offline StubChatModel and structured-output schema registry."""

import threading
from collections.abc import Callable, Mapping
from typing import Any, cast

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel, PrivateAttr, ValidationError

from proviso.errors import ConfigError

StubFactory = Callable[[], Any]

_registry_lock = threading.Lock()
_STUB_REGISTRY: dict[type[BaseModel], StubFactory] = {}


def register_stub[T: BaseModel](
    schema: type[T],
    factory: Callable[[], T | Mapping[str, object]],
) -> None:
    """Register a deterministic example factory for ``schema`` in stub mode."""
    with _registry_lock:
        _STUB_REGISTRY[schema] = factory


def unregister_stub(schema: type[BaseModel]) -> None:
    """Remove a previously registered stub factory (no-op if absent)."""
    with _registry_lock:
        _STUB_REGISTRY.pop(schema, None)


def clear_stub_registry() -> None:
    """Remove all registered stub factories (for test isolation)."""
    with _registry_lock:
        _STUB_REGISTRY.clear()


def _lookup_stub_factory(schema: type[BaseModel]) -> StubFactory:
    with _registry_lock:
        factory = _STUB_REGISTRY.get(schema)
    if factory is None:
        msg = (
            f"No stub factory registered for schema {schema.__name__!r}. "
            f"Register one with register_stub({schema.__name__}, factory) before invoking "
            "structured output in stub mode."
        )
        raise ConfigError(msg)
    return factory


def get_stub_example[T: BaseModel](schema: type[T]) -> T:
    """Return a validated example instance from the stub registry for ``schema``."""
    factory = _lookup_stub_factory(schema)
    raw = factory()
    if isinstance(raw, schema):
        return raw
    return schema.model_validate(raw)


class StubChatModel(BaseChatModel):
    """Deterministic, zero-network LangChain chat model for tests, CI, and M8 load tests."""

    role: str = "stub"
    model_name: str = "stub"
    provider_name: str = "stub"
    max_tokens: int = 2048
    input_tokens_per_call: int = 10
    output_tokens_per_call: int = 5
    response_text: str | None = None
    _generate_calls: int = PrivateAttr(default=0)

    @property
    def _llm_type(self) -> str:
        return "proviso-stub"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "model_name": self.model_name,
            "provider_name": self.provider_name,
            "max_tokens": self.max_tokens,
        }

    @property
    def generate_calls(self) -> int:
        """Number of times ``_generate`` executed (excluding cache hits)."""
        return self._generate_calls

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del messages, stop, run_manager, kwargs
        self._generate_calls += 1
        content = self.response_text if self.response_text is not None else f"stub: {self.role}"
        total = self.input_tokens_per_call + self.output_tokens_per_call
        message = AIMessage(
            content=content,
            usage_metadata={
                "input_tokens": self.input_tokens_per_call,
                "output_tokens": self.output_tokens_per_call,
                "total_tokens": total,
            },
            response_metadata={
                "model_provider": self.provider_name,
                "model_name": self.model_name,
                "role": self.role,
            },
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    def with_structured_output(
        self,
        schema: dict[str, Any] | type,
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, dict[str, Any] | BaseModel]:
        """Return a deterministic structured runnable backed by the stub registry."""
        del kwargs
        if not (isinstance(schema, type) and issubclass(schema, BaseModel)):
            msg = (
                "StubChatModel.with_structured_output only supports Pydantic BaseModel subclasses."
            )
            raise ConfigError(msg)

        # Fail fast if no factory is registered for this schema.
        _lookup_stub_factory(schema)
        model_schema: type[BaseModel] = schema

        def _produce_structured(raw_msg: AIMessage) -> dict[str, Any] | BaseModel:
            factory = _lookup_stub_factory(model_schema)
            try:
                raw_example = factory()
                parsed = (
                    raw_example
                    if isinstance(raw_example, model_schema)
                    else model_schema.model_validate(raw_example)
                )
            except ValidationError as exc:
                if include_raw:
                    return {"raw": raw_msg, "parsed": None, "parsing_error": exc}
                raise

            if include_raw:
                return {"raw": raw_msg, "parsed": parsed, "parsing_error": None}
            return parsed

        pipeline = self | RunnableLambda(_produce_structured)
        return cast(Runnable[LanguageModelInput, dict[str, Any] | BaseModel], pipeline)
