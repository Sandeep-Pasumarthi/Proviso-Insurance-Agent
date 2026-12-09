"""Offline unit tests for ``proviso.llm.stub`` and ``proviso.llm.structured``."""

from collections.abc import Iterator
from typing import Any, cast

import httpx
import pytest
import structlog
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from openrouter.errors import OpenRouterError
from pydantic import BaseModel, Field, ValidationError

from proviso.errors import BudgetExceededError, ConfigError, LLMError
from proviso.llm import (
    FALLBACK_EXCEPTIONS,
    ChatRunnable,
    CostMeter,
    PriceBook,
    StubChatModel,
    clear_stub_registry,
    get_stub_example,
    invoke_structured,
    invoke_structured_sync,
    is_retryable_error,
    register_stub,
    unregister_stub,
)


class _ClaimIntakeResult(BaseModel):
    claim_id: str
    diagnosis: str
    amount_inr: int = Field(gt=0)


class _UnregisteredSchema(BaseModel):
    ok: bool


class _FixedStructuredModel(BaseChatModel):
    """Test double returning a configurable payload or raising from structured output."""

    payload: Any = None
    raise_error: BaseException | None = None

    @property
    def _llm_type(self) -> str:
        return "fixed-structured"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del messages, stop, run_manager, kwargs
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])

    def with_structured_output(
        self,
        schema: dict[str, Any] | type,
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, dict[str, Any] | BaseModel]:
        del schema, include_raw, kwargs

        def _run(_inp: Any) -> Any:
            if self.raise_error is not None:
                raise self.raise_error
            return self.payload

        return cast(Runnable[LanguageModelInput, dict[str, Any] | BaseModel], RunnableLambda(_run))


@pytest.fixture(autouse=True)
def _clean_stub_registry() -> Iterator[None]:
    clear_stub_registry()
    yield
    clear_stub_registry()


def test_stub_plain_invocation_is_deterministic_with_fake_usage() -> None:
    stub = StubChatModel(role="intake")
    reply = stub.invoke([HumanMessage(content="hello")])

    assert isinstance(reply, AIMessage)
    assert reply.content == "stub: intake"
    assert reply.usage_metadata is not None
    assert reply.usage_metadata["input_tokens"] == 10
    assert reply.usage_metadata["output_tokens"] == 5


def test_stub_registry_helpers_and_non_basemodel_guard() -> None:
    register_stub(
        _ClaimIntakeResult,
        lambda: {"claim_id": "CLM-DICT", "diagnosis": "Flu", "amount_inr": 1500},
    )
    from_dict = get_stub_example(_ClaimIntakeResult)
    assert from_dict.claim_id == "CLM-DICT"

    stub = StubChatModel(role="intake")
    direct = stub.with_structured_output(_ClaimIntakeResult, include_raw=False)
    assert direct.invoke([HumanMessage(content="go")]) == from_dict

    register_stub(
        _ClaimIntakeResult,
        lambda: {"claim_id": "CLM-BAD", "diagnosis": "Flu", "amount_inr": -1},
    )
    with pytest.raises(ValidationError):
        direct.invoke([HumanMessage(content="go")])

    with pytest.raises(ConfigError, match="Pydantic BaseModel"):
        stub.with_structured_output({"type": "object"})

    unregister_stub(_ClaimIntakeResult)
    with pytest.raises(ConfigError, match="register_stub"):
        get_stub_example(_ClaimIntakeResult)


async def test_invoke_structured_returns_validated_registered_stub() -> None:
    register_stub(
        _ClaimIntakeResult,
        lambda: _ClaimIntakeResult(claim_id="CLM-001", diagnosis="Cataract", amount_inr=45000),
    )
    stub = StubChatModel(role="intake")
    meter = CostMeter(cap_usd=0.05, max_tokens=400_000, price_book=PriceBook(stub_mode=True))
    cfg: RunnableConfig = {"callbacks": [meter.callback]}

    result = await invoke_structured(
        stub,
        _ClaimIntakeResult,
        [HumanMessage(content="extract intake")],
        config=cfg,
    )

    assert isinstance(result, _ClaimIntakeResult)
    assert result.claim_id == "CLM-001"
    assert result.amount_inr == 45000
    assert meter.call_count == 1
    assert meter.spent_usd == 0.0

    sync_result = invoke_structured_sync(
        stub,
        _ClaimIntakeResult,
        [HumanMessage(content="extract intake")],
    )
    assert sync_result == result


async def test_unregistered_stub_schema_raises_clear_config_error() -> None:
    stub = StubChatModel(role="intake")

    with pytest.raises(ConfigError, match="register_stub"):
        await invoke_structured(
            stub,
            _UnregisteredSchema,
            [HumanMessage(content="extract")],
        )


async def test_validation_failure_raises_llm_error_with_cause_and_no_pii_logged() -> None:
    patient_text = "Patient Ramesh Sharma, diabetic 6 years, UHID 998877"
    register_stub(
        _ClaimIntakeResult,
        lambda: {"claim_id": "CLM-002", "diagnosis": patient_text, "amount_inr": -100},
    )
    stub = StubChatModel(
        role="intake",
        response_text=patient_text,
        metadata={"provider": "openrouter", "model": "z-ai/glm-5.3-flash"},
    )

    with structlog.testing.capture_logs() as captured, pytest.raises(LLMError) as exc_info:
        await invoke_structured(
            stub,
            _ClaimIntakeResult,
            [HumanMessage(content=patient_text)],
        )

    assert exc_info.value.service == "openrouter"
    assert exc_info.value.details["schema"] == "_ClaimIntakeResult"
    assert isinstance(exc_info.value.__cause__, ValidationError)
    # Raw patient/claim content must never appear in logs.
    for log_entry in captured:
        assert patient_text not in str(log_entry)


async def test_invoke_structured_selects_provider_method_and_preserves_retry_and_fallback() -> None:
    methods_seen: list[tuple[str, str | None]] = []
    call_counts: dict[str, int] = {"openrouter": 0, "google": 0}
    req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")

    class _MethodSpyModel(BaseChatModel):
        provider_label: str
        should_fail: bool = False

        @property
        def _llm_type(self) -> str:
            return f"spy-{self.provider_label}"

        def _generate(
            self,
            messages: list[BaseMessage],
            stop: list[str] | None = None,
            run_manager: CallbackManagerForLLMRun | None = None,
            **kwargs: Any,
        ) -> ChatResult:
            del messages, stop, run_manager, kwargs
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])

        def with_structured_output(
            self,
            schema: dict[str, Any] | type,
            *,
            include_raw: bool = False,
            **kwargs: Any,
        ) -> Runnable[LanguageModelInput, dict[str, Any] | BaseModel]:
            del schema, include_raw
            methods_seen.append((self.provider_label, kwargs.get("method")))

            def _run(_inp: Any) -> dict[str, Any]:
                call_counts[self.provider_label] += 1
                if self.should_fail:
                    raise OpenRouterError("rate limited", httpx.Response(429, request=req))
                parsed = _ClaimIntakeResult(
                    claim_id="CLM-FALLBACK",
                    diagnosis="Cataract",
                    amount_inr=25000,
                )
                return {"raw": AIMessage(content="{}"), "parsed": parsed, "parsing_error": None}

            return RunnableLambda(_run)

    primary = _MethodSpyModel(
        provider_label="openrouter",
        should_fail=True,
        metadata={"provider": "openrouter", "model": "deepseek/deepseek-v4.1-flash"},
    ).with_retry(
        retry_if_exception_type=is_retryable_error,
        wait_exponential_jitter=False,
        stop_after_attempt=2,
    )
    fallback = _MethodSpyModel(
        provider_label="google",
        should_fail=False,
        metadata={"provider": "google", "model": "gemini-4-hydrogen"},
    ).with_retry(
        retry_if_exception_type=is_retryable_error,
        wait_exponential_jitter=False,
        stop_after_attempt=1,
    )
    combined = primary.with_fallbacks([fallback], exceptions_to_handle=FALLBACK_EXCEPTIONS)

    result = await invoke_structured(
        combined,
        _ClaimIntakeResult,
        [HumanMessage(content="extract")],
    )

    assert result.claim_id == "CLM-FALLBACK"
    assert call_counts == {"openrouter": 2, "google": 1}
    assert ("openrouter", "function_calling") in methods_seen
    assert ("google", "json_schema") in methods_seen


async def test_invoke_structured_envelope_variants_and_error_paths() -> None:
    valid = _ClaimIntakeResult(claim_id="CLM-10", diagnosis="Appendicitis", amount_inr=80000)

    # 1. Direct schema instance returned without dict envelope.
    direct_model = _FixedStructuredModel(payload=valid)
    assert await invoke_structured(direct_model, _ClaimIntakeResult, []) == valid

    # 2. Dict envelope where `parsed` is a raw dict (validated by schema.model_validate).
    dict_payload = {
        "raw": AIMessage(content="{}"),
        "parsed": {"claim_id": "CLM-11", "diagnosis": "Fever", "amount_inr": 5000},
        "parsing_error": None,
    }
    dict_model = _FixedStructuredModel(payload=dict_payload)
    parsed = invoke_structured_sync(dict_model, _ClaimIntakeResult, [])
    assert parsed.claim_id == "CLM-11"

    # 3. Dict envelope where `parsed` fails Pydantic validation (parsing_error is None).
    bad_parsed = _FixedStructuredModel(
        payload={"raw": AIMessage(content="{}"), "parsed": {"claim_id": "X"}, "parsing_error": None}
    )
    with pytest.raises(LLMError) as bad_exc:
        await invoke_structured(bad_parsed, _ClaimIntakeResult, [])
    assert isinstance(bad_exc.value.__cause__, ValidationError)

    # 4. Non-mapping envelope raises LLMError.
    weird_model = _FixedStructuredModel(payload="not-a-dict")
    with pytest.raises(LLMError, match="unexpected type str"):
        invoke_structured_sync(weird_model, _ClaimIntakeResult, [])

    # 5. Direct ValidationError and generic exception from runnable both wrap into LLMError.
    with pytest.raises(ValidationError) as val_info:
        _ClaimIntakeResult.model_validate({"claim_id": "X"})
    val_model = _FixedStructuredModel(raise_error=val_info.value)
    with pytest.raises(LLMError) as val_exc:
        await invoke_structured(val_model, _ClaimIntakeResult, [])
    assert isinstance(val_exc.value.__cause__, ValidationError)

    boom_model = _FixedStructuredModel(raise_error=RuntimeError("boom"))
    with pytest.raises(LLMError, match="RuntimeError") as sync_exc:
        invoke_structured_sync(boom_model, _ClaimIntakeResult, [])
    assert isinstance(sync_exc.value.__cause__, RuntimeError)

    # 6. Non-chat runnable raises ConfigError.
    def _plain_fn(_inp: Any) -> AIMessage:
        return AIMessage(content="x")

    not_a_model = cast(ChatRunnable, RunnableLambda(_plain_fn))
    with pytest.raises(ConfigError, match="Expected a chat model"):
        await invoke_structured(not_a_model, _ClaimIntakeResult, [])


async def test_invoke_structured_does_not_wrap_budget_exceeded() -> None:
    register_stub(
        _ClaimIntakeResult,
        lambda: _ClaimIntakeResult(claim_id="CLM-003", diagnosis="Knee", amount_inr=50000),
    )
    stub = StubChatModel(role="intake", max_tokens=2000)
    meter = CostMeter(cap_usd=0.05, max_tokens=100, price_book=PriceBook(stub_mode=True))
    cfg: RunnableConfig = {"callbacks": [meter.callback]}

    with pytest.raises(BudgetExceededError):
        await invoke_structured(
            stub,
            _ClaimIntakeResult,
            [HumanMessage(content="extract")],
            config=cfg,
        )

    with pytest.raises(BudgetExceededError):
        invoke_structured_sync(
            stub,
            _ClaimIntakeResult,
            [HumanMessage(content="extract")],
            config=cfg,
        )
