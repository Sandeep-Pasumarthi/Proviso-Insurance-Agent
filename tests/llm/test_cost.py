"""Offline unit tests for ``proviso.llm.cost`` (CostMeter & CostMeterCallback)."""

import asyncio
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
import structlog
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult, LLMResult
from langchain_core.runnables import RunnableConfig

from proviso.config import GoogleModelPrice, load_limits_config, load_settings
from proviso.errors import BudgetExceededError
from proviso.llm import (
    CostMeter,
    ModelPrice,
    PriceBook,
    StubChatModel,
    estimate_input_tokens,
)

REPO_CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


class _ReportedCostChatModel(BaseChatModel):
    """Fake OpenRouter model returning automatic ``response_metadata['cost']``."""

    reported_cost: float
    input_tokens: int = 100
    output_tokens: int = 50

    @property
    def _llm_type(self) -> str:
        return "fake-openrouter-cost"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del messages, stop, run_manager, kwargs
        msg = AIMessage(
            content="pong",
            usage_metadata={
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "total_tokens": self.input_tokens + self.output_tokens,
            },
            response_metadata={
                "model_provider": "openrouter",
                "cost": self.reported_cost,
                "cost_details": {"upstream_inference_cost": self.reported_cost},
            },
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])


class _CountingTokenModel(StubChatModel):
    """Stub model implementing ``get_num_tokens_from_messages``."""

    def get_num_tokens_from_messages(
        self,
        messages: list[BaseMessage],
        tools: Any = None,
    ) -> int:
        del tools
        return 42 * len(messages)


class _FailingTokenModel(StubChatModel):
    """Stub model whose tokenizer raises so heuristic fallback is exercised."""

    def get_num_tokens_from_messages(
        self,
        messages: list[BaseMessage],
        tools: Any = None,
    ) -> int:
        del messages, tools
        raise RuntimeError("tokenizer unavailable")


def _priced_model(
    *,
    provider: str = "google",
    model: str = "gemini-4-hydrogen",
    max_tokens: int = 1000,
    input_tokens: int = 100,
    output_tokens: int = 50,
) -> StubChatModel:
    return StubChatModel(
        role="verifier",
        provider_name=provider,
        model_name=model,
        max_tokens=max_tokens,
        input_tokens_per_call=input_tokens,
        output_tokens_per_call=output_tokens,
        metadata={"provider": provider, "model": model, "max_tokens": max_tokens},
    )


def test_cost_meter_callback_has_raise_error_true() -> None:
    meter = CostMeter(cap_usd=0.05, max_tokens=400_000, price_book=PriceBook(stub_mode=True))
    assert meter.callback.raise_error is True
    assert meter.cap_usd == 0.05
    assert meter.max_tokens == 400_000


def test_cost_meter_for_run_uses_profile_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROVISO_LLM__CONFIG_DIR", str(REPO_CONFIG_DIR))
    settings = load_settings(_env_file=None)
    limits = load_limits_config(REPO_CONFIG_DIR)
    meter = CostMeter.for_run(settings, limits, PriceBook(stub_mode=True))

    assert meter.cap_usd == limits.max_cost_usd_per_claim.for_profile("dev")
    assert meter.max_tokens == limits.max_tokens_per_claim
    assert meter.token_model is None


def test_cost_meter_accumulates_google_token_times_price() -> None:
    book = PriceBook(google_prices={"gemini-4-hydrogen": GoogleModelPrice(input=1.50, output=7.50)})
    meter = CostMeter(cap_usd=1.00, max_tokens=400_000, price_book=book)
    model = _priced_model(
        provider="google",
        model="gemini-4-hydrogen",
        max_tokens=1000,
        input_tokens=1000,
        output_tokens=200,
    )
    cfg: RunnableConfig = {"callbacks": [meter.callback]}

    model.invoke([HumanMessage(content="first")], config=cfg)
    model.invoke([HumanMessage(content="second")], config=cfg)

    # Per call: (1000 * 1.50 + 200 * 7.50) / 1_000_000 = 0.003 USD.
    assert meter.call_count == 2
    assert meter.input_tokens == 2000
    assert meter.output_tokens == 400
    assert meter.total_tokens == 2400
    assert meter.spent_usd == pytest.approx(0.006)
    summary = meter.summary()
    assert summary["call_count"] == 2
    assert summary["spent_usd"] == pytest.approx(0.006)


def test_projected_budget_raises_before_generate_is_called() -> None:
    book = PriceBook(google_prices={"gemini-4-hydrogen": GoogleModelPrice(input=1.50, output=7.50)})
    # Worst-case output cost for max_tokens=4096 at $7.50/1M is $0.03072 > $0.01 cap.
    meter = CostMeter(cap_usd=0.01, max_tokens=400_000, price_book=book)
    model = _priced_model(provider="google", model="gemini-4-hydrogen", max_tokens=4096)
    cfg: RunnableConfig = {"callbacks": [meter.callback]}

    with pytest.raises(BudgetExceededError) as exc_info:
        model.invoke([HumanMessage(content="check policy")], config=cfg)

    # Critical guarantee: _generate was NEVER called.
    assert model.generate_calls == 0
    assert meter.call_count == 0
    assert meter.spent_usd == 0.0
    assert exc_info.value.details["cap_usd"] == 0.01
    assert exc_info.value.details["model"] == "google:gemini-4-hydrogen"


def test_token_cap_raises_before_generate_is_called() -> None:
    book = PriceBook(stub_mode=True)
    meter = CostMeter(cap_usd=10.0, max_tokens=500, price_book=book)
    model = _priced_model(provider="stub", model="stub:intake", max_tokens=600)
    cfg: RunnableConfig = {"callbacks": [meter.callback]}

    with pytest.raises(BudgetExceededError) as exc_info:
        model.invoke([HumanMessage(content="too many projected tokens")], config=cfg)

    assert model.generate_calls == 0
    assert exc_info.value.details["reason"] == "max_tokens"


def test_openrouter_reported_cost_takes_precedence_over_pricebook() -> None:
    book = PriceBook(
        openrouter_prices={
            "z-ai/glm-5.3-flash": ModelPrice(input_per_million=0.04, output_per_million=0.08)
        }
    )
    meter = CostMeter(cap_usd=0.05, max_tokens=400_000, price_book=book)
    model = _ReportedCostChatModel(
        reported_cost=0.000123,
        input_tokens=100,
        output_tokens=50,
        metadata={
            "provider": "openrouter",
            "model": "z-ai/glm-5.3-flash",
            "max_tokens": 512,
        },
    )
    cfg: RunnableConfig = {"callbacks": [meter.callback]}

    model.invoke([HumanMessage(content="ping")], config=cfg)

    assert meter.call_count == 1
    assert meter.spent_usd == pytest.approx(0.000123)
    assert meter.input_tokens == 100
    assert meter.output_tokens == 50


def test_unknown_price_falls_back_to_spent_ge_cap_and_warns() -> None:
    book = PriceBook(google_prices={}, openrouter_prices={})
    meter = CostMeter(cap_usd=0.05, max_tokens=400_000, price_book=book)
    model = _priced_model(provider="openrouter", model="mystery/model", max_tokens=500)
    cfg: RunnableConfig = {"callbacks": [meter.callback]}

    with structlog.testing.capture_logs() as captured:
        model.invoke([HumanMessage(content="ok while under cap")], config=cfg)
    assert model.generate_calls == 1
    assert any(entry["event"] == "cost.unknown_model_price" for entry in captured)
    assert any(entry["event"] == "cost.unknown_model_price_post_call" for entry in captured)

    # Once spent reaches cap, even an unknown-price model is blocked before calling.
    meter.record_usage(
        provider="openrouter",
        model="mystery/model",
        input_tokens=10,
        output_tokens=10,
        reported_cost_usd=0.05,
    )
    with pytest.raises(BudgetExceededError):
        model.invoke([HumanMessage(content="blocked at cap")], config=cfg)
    assert model.generate_calls == 1


def test_callback_handles_error_cleanup_fallback_metadata_and_total_cost_zero() -> None:
    book = PriceBook(google_prices={"gemini-4-hydrogen": GoogleModelPrice(input=1.50, output=7.50)})
    meter = CostMeter(cap_usd=1.00, max_tokens=400_000, price_book=book)
    cb = meter.callback

    # Exercise serialized["id"] fallback provider detection + default max_tokens + on_llm_error.
    for class_path in (
        ["langchain_openrouter", "ChatOpenRouter"],
        ["langchain_google_genai", "ChatGoogleGenerativeAI"],
        ["proviso", "StubChatModel"],
        ["custom", "OtherChatModel"],
    ):
        run_id = uuid4()
        cb.on_chat_model_start(
            {"id": class_path, "kwargs": {}},
            [[HumanMessage(content="hello")]],
            run_id=run_id,
            metadata={},
            invocation_params={},
        )
        cb.on_llm_error(RuntimeError("transient"), run_id=run_id)

    # Exercise ls_provider / ls_model_name metadata fallback + total_cost == 0 cache detection.
    cached_run = uuid4()
    cb.on_chat_model_start(
        {"id": []},
        [[HumanMessage(content="cached")]],
        run_id=cached_run,
        metadata={"ls_provider": "google", "ls_model_name": "gemini-4-hydrogen"},
        invocation_params={"max_output_tokens": 256},
    )
    cached_usage: Any = {
        "input_tokens": 10,
        "output_tokens": 5,
        "total_tokens": 15,
        "total_cost": 0,
    }
    cached_msg = AIMessage(content="cached reply", usage_metadata=cached_usage)
    cb.on_llm_end(LLMResult(generations=[[ChatGeneration(message=cached_msg)]]), run_id=cached_run)
    assert meter.cache_hits == 1
    assert meter.call_count == 0
    assert meter.spent_usd == 0.0


async def test_concurrent_ainvoke_accumulates_exactly() -> None:
    book = PriceBook(
        openrouter_prices={
            "z-ai/glm-5.3-flash": ModelPrice(input_per_million=1.00, output_per_million=2.00)
        }
    )
    meter = CostMeter(cap_usd=5.00, max_tokens=1_000_000, price_book=book)
    model = _priced_model(
        provider="openrouter",
        model="z-ai/glm-5.3-flash",
        max_tokens=100,
        input_tokens=50,
        output_tokens=25,
    )
    cfg: RunnableConfig = {"callbacks": [meter.callback]}

    await asyncio.gather(
        *(model.ainvoke([HumanMessage(content=f"msg-{i}")], config=cfg) for i in range(100))
    )

    # Per call: (50 * 1.0 + 25 * 2.0) / 1_000_000 = 0.0001 USD; 100 calls = 0.01 USD.
    assert meter.call_count == 100
    assert meter.input_tokens == 5_000
    assert meter.output_tokens == 2_500
    assert meter.total_tokens == 7_500
    assert meter.spent_usd == pytest.approx(0.01)


def test_estimate_input_tokens_prefers_model_method_else_heuristic() -> None:
    msgs = [HumanMessage(content="a" * 35)]
    # Fallback heuristic: ceil(35 / 3.5) == 10.
    assert estimate_input_tokens(msgs) == 10
    assert estimate_input_tokens([]) == 0
    assert estimate_input_tokens([HumanMessage(content="")]) == 0
    assert estimate_input_tokens([HumanMessage(content=[{"type": "text", "text": "hello"}])]) >= 1

    counting_model = _CountingTokenModel(role="intake")
    assert estimate_input_tokens(msgs, model=counting_model) == 42

    failing_model = _FailingTokenModel(role="intake")
    assert estimate_input_tokens(msgs, model=failing_model) == 10
