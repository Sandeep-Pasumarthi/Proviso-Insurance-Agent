"""Model price book combining Google YAML pricing and OpenRouter's /models catalog."""

import json
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Self, cast

import httpx
from pydantic import BaseModel, ConfigDict, Field

from proviso.config import GoogleModelPrice, ModelRef, ModelsConfig, ProviderName, Settings
from proviso.observability import get_logger

_log = get_logger(__name__)

DEFAULT_OPENROUTER_CACHE_PATH = Path(".cache/openrouter_models.json")
DEFAULT_CACHE_TTL_SECONDS = 24.0 * 60.0 * 60.0
DEFAULT_FETCH_TIMEOUT_S = 10.0
_TOKENS_PER_MILLION = 1_000_000.0


class ModelPrice(BaseModel):
    """Per-million-token USD prices for a single model."""

    model_config = ConfigDict(frozen=True)

    input_per_million: float = Field(ge=0.0)
    output_per_million: float = Field(ge=0.0)

    def cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        """Compute exact USD cost from token counts (pure Python arithmetic)."""
        safe_in = max(0, input_tokens)
        safe_out = max(0, output_tokens)
        return (
            safe_in * self.input_per_million + safe_out * self.output_per_million
        ) / _TOKENS_PER_MILLION


_ZERO_PRICE = ModelPrice(input_per_million=0.0, output_per_million=0.0)


def _parse_per_token_price(raw: object) -> float | None:
    """Convert an OpenRouter USD-per-token value into USD per 1M tokens.

    Returns ``None`` for missing, non-numeric, or negative sentinel values
    (such as ``"-1"`` used by dynamic OpenRouter routers).
    """
    if not isinstance(raw, str | int | float) or isinstance(raw, bool):
        return None
    try:
        per_token = float(raw)
    except ValueError:
        return None
    if per_token < 0.0:
        return None
    return per_token * _TOKENS_PER_MILLION


def parse_openrouter_models_payload(payload: object) -> dict[str, ModelPrice]:
    """Extract ``model_id -> ModelPrice`` from OpenRouter's ``GET /api/v1/models`` JSON."""
    if not isinstance(payload, Mapping):
        return {}

    payload_map = cast(Mapping[str, object], payload)
    raw_data = payload_map.get("data")
    if not isinstance(raw_data, list):
        return {}

    prices: dict[str, ModelPrice] = {}
    for entry in cast(list[object], raw_data):
        if not isinstance(entry, Mapping):
            continue
        entry_map = cast(Mapping[str, object], entry)
        model_id = entry_map.get("id")
        pricing = entry_map.get("pricing")
        if not isinstance(model_id, str) or not model_id or not isinstance(pricing, Mapping):
            continue
        pricing_map = cast(Mapping[str, object], pricing)
        input_per_m = _parse_per_token_price(pricing_map.get("prompt"))
        output_per_m = _parse_per_token_price(pricing_map.get("completion"))
        if input_per_m is None or output_per_m is None:
            continue
        prices[model_id] = ModelPrice(
            input_per_million=input_per_m,
            output_per_million=output_per_m,
        )
    return prices


class PriceBook:
    """Thread-safe lookup table of model token prices for pre-call budget projection."""

    def __init__(
        self,
        *,
        google_prices: Mapping[str, GoogleModelPrice] | None = None,
        openrouter_prices: Mapping[str, ModelPrice] | None = None,
        stub_mode: bool = False,
        openrouter_base_url: str = "https://openrouter.ai/api/v1",
        cache_path: Path = DEFAULT_OPENROUTER_CACHE_PATH,
        ttl_seconds: float = DEFAULT_CACHE_TTL_SECONDS,
        fetch_timeout_s: float = DEFAULT_FETCH_TIMEOUT_S,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._stub_mode = stub_mode
        self._openrouter_base_url = openrouter_base_url.rstrip("/")
        self._cache_path = cache_path
        self._ttl_seconds = ttl_seconds
        self._fetch_timeout_s = fetch_timeout_s
        self._transport = transport

        self._google_prices: dict[str, ModelPrice] = {
            model: ModelPrice(input_per_million=price.input, output_per_million=price.output)
            for model, price in (google_prices or {}).items()
        }
        self._openrouter_prices: dict[str, ModelPrice] = dict(openrouter_prices or {})
        self._openrouter_loaded: bool = openrouter_prices is not None

    @classmethod
    def from_config(
        cls,
        settings: Settings,
        models_config: ModelsConfig,
        *,
        cache_path: Path = DEFAULT_OPENROUTER_CACHE_PATH,
        ttl_seconds: float = DEFAULT_CACHE_TTL_SECONDS,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> Self:
        """Build a ``PriceBook`` seeded from ``Settings`` and ``config/models.yaml``."""
        return cls(
            google_prices=models_config.google_pricing_usd_per_million,
            stub_mode=settings.llm.mode == "stub",
            openrouter_base_url=str(settings.openrouter.base_url),
            cache_path=cache_path,
            ttl_seconds=ttl_seconds,
            transport=transport,
        )

    @property
    def stub_mode(self) -> bool:
        """Return True when this price book is operating in offline stub mode."""
        return self._stub_mode

    def _read_disk_cache(self) -> tuple[float, dict[str, ModelPrice]] | None:
        if not self._cache_path.is_file():
            return None
        try:
            raw_text = self._cache_path.read_text(encoding="utf-8")
            parsed: object = json.loads(raw_text)
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(parsed, Mapping):
            return None

        parsed_map = cast(Mapping[str, object], parsed)
        fetched_at = parsed_map.get("fetched_at")
        raw_prices = parsed_map.get("prices")
        if (
            not isinstance(fetched_at, int | float)
            or isinstance(fetched_at, bool)
            or not isinstance(raw_prices, Mapping)
        ):
            return None

        prices: dict[str, ModelPrice] = {}
        for model_id, item in cast(Mapping[str, object], raw_prices).items():
            if not isinstance(item, Mapping):
                continue
            item_map = cast(Mapping[str, object], item)
            inp = item_map.get("input_per_million")
            out = item_map.get("output_per_million")
            if (
                isinstance(inp, int | float)
                and not isinstance(inp, bool)
                and isinstance(out, int | float)
                and not isinstance(out, bool)
                and inp >= 0.0
                and out >= 0.0
            ):
                prices[model_id] = ModelPrice(
                    input_per_million=float(inp),
                    output_per_million=float(out),
                )
        return float(fetched_at), prices

    def _write_disk_cache(self, fetched_at: float, prices: Mapping[str, ModelPrice]) -> None:
        payload = {
            "fetched_at": fetched_at,
            "prices": {
                model_id: {
                    "input_per_million": price.input_per_million,
                    "output_per_million": price.output_per_million,
                }
                for model_id, price in prices.items()
            },
        }
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            self._cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError:
            _log.warning("pricing.cache_write_failed", path=str(self._cache_path), exc_info=True)

    async def load_openrouter_prices(self, *, force_refresh: bool = False) -> None:
        """Load OpenRouter model prices once per process using a 24 h disk cache.

        In stub mode this is a complete no-op (never touches network or disk).
        If the remote fetch fails, falls back to a stale disk cache if present;
        otherwise logs a warning and leaves OpenRouter prices unavailable.
        """
        if self._stub_mode:
            return

        with self._lock:
            if self._openrouter_loaded and not force_refresh:
                return

        now = time.time()
        cached = self._read_disk_cache()
        if not force_refresh and cached is not None:
            fetched_at, cached_prices = cached
            if (now - fetched_at) < self._ttl_seconds:
                with self._lock:
                    self._openrouter_prices = cached_prices
                    self._openrouter_loaded = True
                return

        models_url = f"{self._openrouter_base_url}/models"
        try:
            async with httpx.AsyncClient(
                timeout=self._fetch_timeout_s,
                transport=self._transport,
            ) as client:
                response = await client.get(models_url)
                response.raise_for_status()
                raw_json: object = response.json()
            fetched_prices = parse_openrouter_models_payload(raw_json)
            if not fetched_prices:
                msg = "OpenRouter /models response contained no valid pricing entries."
                raise ValueError(msg)
        except (httpx.HTTPError, OSError, ValueError) as exc:
            if cached is not None:
                _, stale_prices = cached
                _log.warning(
                    "pricing.openrouter_stale_cache_used",
                    url=models_url,
                    error_type=type(exc).__name__,
                    models_loaded=len(stale_prices),
                )
                with self._lock:
                    self._openrouter_prices = stale_prices
                    self._openrouter_loaded = True
                return

            _log.warning(
                "pricing.openrouter_unavailable",
                url=models_url,
                error_type=type(exc).__name__,
            )
            with self._lock:
                self._openrouter_loaded = True
            return

        self._write_disk_cache(now, fetched_prices)
        with self._lock:
            self._openrouter_prices = fetched_prices
            self._openrouter_loaded = True

    def price_for_parts(self, provider: str, model: str) -> ModelPrice | None:
        """Look up USD/1M prices by ``(provider, model)`` strings."""
        if self._stub_mode or provider == "stub":
            return _ZERO_PRICE

        with self._lock:
            if provider == "google":
                return self._google_prices.get(model)
            if provider == "openrouter":
                return self._openrouter_prices.get(model)
        return None

    def price_for(self, ref: ModelRef) -> ModelPrice | None:
        """Return ``ModelPrice`` for a ``ModelRef``, or ``None`` if unknown."""
        provider: ProviderName = ref.provider
        return self.price_for_parts(provider, ref.model)


_process_lock = threading.Lock()
_cached_price_book: PriceBook | None = None
_cached_key: tuple[str, str, str] | None = None


def get_price_book(settings: Settings, models_config: ModelsConfig) -> PriceBook:
    """Return a process-wide cached ``PriceBook`` for the active settings."""
    global _cached_key, _cached_price_book
    cache_key = (
        settings.llm.mode,
        str(settings.llm.config_dir),
        str(settings.openrouter.base_url),
    )
    with _process_lock:
        if _cached_price_book is None or _cached_key != cache_key:
            _cached_price_book = PriceBook.from_config(settings, models_config)
            _cached_key = cache_key
        return _cached_price_book


def reset_price_book_cache() -> None:
    """Clear the process-wide cached ``PriceBook`` (for unit tests)."""
    global _cached_key, _cached_price_book
    with _process_lock:
        _cached_price_book = None
        _cached_key = None
