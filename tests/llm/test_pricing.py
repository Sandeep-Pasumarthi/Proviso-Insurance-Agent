"""Offline unit tests for ``proviso.llm.pricing``."""

import json
import time
from pathlib import Path

import httpx
import pytest
import structlog

from proviso.config import ModelRef, load_models_config, load_settings
from proviso.llm import ModelPrice, PriceBook, get_price_book, reset_price_book_cache

REPO_CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"

CANNED_OPENROUTER_MODELS = {
    "data": [
        {
            "id": "z-ai/glm-5.3-flash",
            "pricing": {"prompt": "0.00000004", "completion": "0.00000008"},
        },
        {
            "id": "deepseek/deepseek-v4.1-flash",
            "pricing": {"prompt": "0.00000005", "completion": "0.00000048"},
        },
        {
            "id": "openrouter/auto",
            "pricing": {"prompt": "-1", "completion": "-1"},
        },
    ]
}


def test_google_prices_come_from_models_yaml() -> None:
    models_cfg = load_models_config(REPO_CONFIG_DIR)
    book = PriceBook(google_prices=models_cfg.google_pricing_usd_per_million)

    hydrogen = book.price_for(ModelRef.parse("google:gemini-4-hydrogen"))
    assert hydrogen is not None
    assert hydrogen.input_per_million == pytest.approx(1.50)
    assert hydrogen.output_per_million == pytest.approx(7.50)
    assert hydrogen.cost_usd(1_000_000, 1_000_000) == pytest.approx(9.00)

    assert book.price_for(ModelRef.parse("google:unknown-gemini")) is None


async def test_openrouter_prices_parsed_and_cached_with_ttl(tmp_path: Path) -> None:
    calls = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.url.path.endswith("/models")
        return httpx.Response(200, json=CANNED_OPENROUTER_MODELS)

    cache_file = tmp_path / ".cache" / "openrouter_models.json"
    transport = httpx.MockTransport(_handler)
    book = PriceBook(cache_path=cache_file, ttl_seconds=3600.0, transport=transport)

    await book.load_openrouter_prices()
    assert calls == 1
    assert cache_file.is_file()

    glm = book.price_for(ModelRef.parse("openrouter:z-ai/glm-5.3-flash"))
    assert glm is not None
    assert glm.input_per_million == pytest.approx(0.04)
    assert glm.output_per_million == pytest.approx(0.08)

    # Dynamic router sentinel ("-1") is excluded so it never creates negative costs.
    assert book.price_for(ModelRef.parse("openrouter:openrouter/auto")) is None
    assert book.price_for(ModelRef.parse("openrouter:unknown/model")) is None

    # A second PriceBook reading the fresh disk cache makes zero HTTP calls.
    book2 = PriceBook(cache_path=cache_file, ttl_seconds=3600.0, transport=transport)
    await book2.load_openrouter_prices()
    assert calls == 1
    deepseek = book2.price_for(ModelRef.parse("openrouter:deepseek/deepseek-v4.1-flash"))
    assert deepseek is not None
    assert deepseek.input_per_million == pytest.approx(0.05)
    assert deepseek.output_per_million == pytest.approx(0.48)


async def test_openrouter_fetch_failure_uses_stale_cache(tmp_path: Path) -> None:
    cache_file = tmp_path / "openrouter_models.json"
    stale_payload = {
        "fetched_at": time.time() - (48 * 3600),
        "prices": {"z-ai/glm-5.3-flash": {"input_per_million": 0.04, "output_per_million": 0.08}},
    }
    cache_file.write_text(json.dumps(stale_payload), encoding="utf-8")

    def _failing_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="service unavailable")

    book = PriceBook(
        cache_path=cache_file,
        ttl_seconds=3600.0,
        transport=httpx.MockTransport(_failing_handler),
    )

    with structlog.testing.capture_logs() as captured:
        await book.load_openrouter_prices()

    price = book.price_for(ModelRef.parse("openrouter:z-ai/glm-5.3-flash"))
    assert price is not None
    assert price.input_per_million == pytest.approx(0.04)
    assert any(entry["event"] == "pricing.openrouter_stale_cache_used" for entry in captured)


async def test_openrouter_fetch_failure_without_cache_returns_none_and_warns(
    tmp_path: Path,
) -> None:
    def _error_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline", request=request)

    book = PriceBook(
        cache_path=tmp_path / "missing.json",
        transport=httpx.MockTransport(_error_handler),
    )

    with structlog.testing.capture_logs() as captured:
        await book.load_openrouter_prices()

    assert book.price_for(ModelRef.parse("openrouter:z-ai/glm-5.3-flash")) is None
    assert any(entry["event"] == "pricing.openrouter_unavailable" for entry in captured)


async def test_stub_mode_never_fetches_and_returns_zero_price(tmp_path: Path) -> None:
    def _must_not_fetch(request: httpx.Request) -> httpx.Response:
        msg = f"Stub mode must never fetch {request.url}"
        raise AssertionError(msg)

    book = PriceBook(
        stub_mode=True,
        cache_path=tmp_path / "never_created.json",
        transport=httpx.MockTransport(_must_not_fetch),
    )
    await book.load_openrouter_prices()

    price = book.price_for(ModelRef.parse("openrouter:z-ai/glm-5.3-flash"))
    assert price == ModelPrice(input_per_million=0.0, output_per_million=0.0)
    assert not (tmp_path / "never_created.json").exists()


def test_get_price_book_caches_per_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_price_book_cache()
    monkeypatch.setenv("PROVISO_LLM__CONFIG_DIR", str(REPO_CONFIG_DIR))
    settings = load_settings(_env_file=None)
    models_cfg = load_models_config(REPO_CONFIG_DIR)

    first = get_price_book(settings, models_cfg)
    second = get_price_book(settings, models_cfg)
    assert first is second

    reset_price_book_cache()
    third = get_price_book(settings, models_cfg)
    assert third is not first
