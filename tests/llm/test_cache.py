"""Offline unit tests for ``proviso.llm.cache`` (SQLiteCache + $0 cost hits)."""

import warnings
from collections.abc import Iterator
from pathlib import Path

import pytest
from langchain_core._api import LangChainBetaWarning
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from proviso.config import GoogleModelPrice, load_settings
from proviso.llm import (
    CostMeter,
    PriceBook,
    StubChatModel,
    configure_llm_cache,
    disable_llm_cache,
    enable_llm_cache,
)


@pytest.fixture(autouse=True)
def _reset_global_llm_cache() -> Iterator[None]:
    disable_llm_cache()
    yield
    disable_llm_cache()


def test_sqlite_cache_hits_on_identical_prompt_costs_zero_and_misses_on_change(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "llm.sqlite"
    cache = enable_llm_cache(db_path)
    assert cache.database_path == db_path

    book = PriceBook(google_prices={"gemini-4-hydrogen": GoogleModelPrice(input=1.50, output=7.50)})
    meter = CostMeter(cap_usd=1.00, max_tokens=400_000, price_book=book)
    model = StubChatModel(
        role="verifier",
        provider_name="google",
        model_name="gemini-4-hydrogen",
        max_tokens=1000,
        input_tokens_per_call=1000,
        output_tokens_per_call=200,
        metadata={"provider": "google", "model": "gemini-4-hydrogen", "max_tokens": 1000},
    )
    cfg: RunnableConfig = {"callbacks": [meter.callback]}

    # 1. Cold call -> miss -> executes _generate and bills $0.003.
    first = model.invoke([HumanMessage(content="Evaluate clause 4.2")], config=cfg)
    assert first.content == "stub: verifier"
    assert model.generate_calls == 1
    assert meter.call_count == 1
    assert meter.cache_hits == 0
    assert meter.spent_usd == pytest.approx(0.003)

    # 2. Identical call -> cache hit -> _generate NOT called, cost stays $0.003, no beta warning!
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        second = model.invoke([HumanMessage(content="Evaluate clause 4.2")], config=cfg)
    assert not any(issubclass(w.category, LangChainBetaWarning) for w in caught)
    assert second.content == "stub: verifier"
    assert model.generate_calls == 1
    assert meter.call_count == 1
    assert meter.cache_hits == 1
    assert meter.spent_usd == pytest.approx(0.003)

    # 3. Changed prompt -> cache miss -> _generate called again, cost becomes $0.006.
    third = model.invoke([HumanMessage(content="Evaluate clause 4.3")], config=cfg)
    assert third.content == "stub: verifier"
    assert model.generate_calls == 2
    assert meter.call_count == 2
    assert meter.cache_hits == 1
    assert meter.spent_usd == pytest.approx(0.006)

    cache.clear()
    model.invoke([HumanMessage(content="Evaluate clause 4.2")], config=cfg)
    assert model.generate_calls == 3


async def test_sqlite_cache_works_with_async_ainvoke(tmp_path: Path) -> None:
    enable_llm_cache(tmp_path / "async.sqlite")
    book = PriceBook(google_prices={"gemini-4-hydrogen": GoogleModelPrice(input=1.50, output=7.50)})
    meter = CostMeter(cap_usd=1.00, max_tokens=400_000, price_book=book)
    model = StubChatModel(
        role="intake",
        provider_name="google",
        model_name="gemini-4-hydrogen",
        max_tokens=1000,
        input_tokens_per_call=1000,
        output_tokens_per_call=200,
        metadata={"provider": "google", "model": "gemini-4-hydrogen", "max_tokens": 1000},
    )
    cfg: RunnableConfig = {"callbacks": [meter.callback]}

    await model.ainvoke([HumanMessage(content="async prompt")], config=cfg)
    await model.ainvoke([HumanMessage(content="async prompt")], config=cfg)

    assert model.generate_calls == 1
    assert meter.call_count == 1
    assert meter.cache_hits == 1
    assert meter.spent_usd == pytest.approx(0.003)


def test_configure_llm_cache_respects_settings(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings_off = load_settings(_env_file=None)
    assert configure_llm_cache(settings_off) is None

    db_path = tmp_path / "eval.sqlite"
    monkeypatch.setenv("PROVISO_LLM__CACHE", "sqlite")
    monkeypatch.setenv("PROVISO_LLM__CACHE_PATH", str(db_path))
    settings_on = load_settings(_env_file=None)
    cache = configure_llm_cache(settings_on)
    assert cache is not None
    assert db_path.is_file()
