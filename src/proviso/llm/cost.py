"""Per-run LLM cost and token meter enforced before every provider call."""

from __future__ import annotations

import math
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Self, cast
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, Generation, LLMResult

from proviso.config import LimitsConfig, Settings
from proviso.errors import BudgetExceededError
from proviso.llm.cache import CACHE_HIT_FLAG
from proviso.llm.pricing import PriceBook
from proviso.observability import get_logger

_log = get_logger(__name__)

# Deliberate conservative over-estimate (~4 chars/token in English prose, so
# dividing by 3.5 errs on the safe side when projecting pre-call budget).
_CHARS_PER_TOKEN_HEURISTIC = 3.5
_DEFAULT_MAX_OUTPUT_TOKENS = 4096


def _message_char_length(message: BaseMessage) -> int:
    content = message.content
    if isinstance(content, str):
        return len(content)
    return len(str(content))


def estimate_input_tokens(
    messages: Sequence[BaseMessage],
    *,
    model: BaseChatModel | None = None,
) -> int:
    """Estimate input token count for pre-call budget projection.

    Uses ``model.get_num_tokens_from_messages`` when ``model`` is supplied and
    its tokenizer succeeds; otherwise falls back to a conservative
    ``ceil(characters / 3.5)`` over-estimate.
    """
    if not messages:
        return 0

    if model is not None:
        try:
            count = model.get_num_tokens_from_messages(list(messages))
            if count > 0:
                return int(count)
        except Exception:  # noqa: S110 - intentionally fall back when tokenizer is absent
            pass

    total_chars = sum(_message_char_length(msg) for msg in messages)
    if total_chars == 0:
        return 0
    return max(1, math.ceil(total_chars / _CHARS_PER_TOKEN_HEURISTIC))


def _coerce_non_negative_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value >= 0:
        return value
    return None


def _coerce_non_negative_float(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float) and value >= 0.0:
        return float(value)
    return None


def _as_str_mapping(value: object) -> Mapping[str, object]:
    if isinstance(value, Mapping):
        return cast(Mapping[str, object], value)
    return {}


def _extract_provider_and_model(
    serialized: Mapping[str, object],
    metadata: Mapping[str, object],
    invocation_params: Mapping[str, object],
) -> tuple[str, str]:
    provider = metadata.get("provider")
    model = metadata.get("model")

    if not isinstance(provider, str) or not provider:
        ls_provider = metadata.get("ls_provider")
        if isinstance(ls_provider, str) and ls_provider:
            provider = ls_provider
        else:
            raw_id = serialized.get("id")
            id_joined = (
                ".".join(str(part) for part in cast(list[object], raw_id))
                if isinstance(raw_id, list)
                else ""
            )
            lowered = id_joined.lower()
            if "openrouter" in lowered:
                provider = "openrouter"
            elif "google" in lowered:
                provider = "google"
            elif "stub" in lowered:
                provider = "stub"
            else:
                provider = "unknown"

    if not isinstance(model, str) or not model:
        kwargs_map = _as_str_mapping(serialized.get("kwargs"))
        for candidate in (
            metadata.get("ls_model_name"),
            invocation_params.get("model"),
            invocation_params.get("model_name"),
            kwargs_map.get("model"),
            kwargs_map.get("model_name"),
        ):
            if isinstance(candidate, str) and candidate:
                model = candidate
                break
        else:
            model = "unknown"

    return provider, model


def _extract_max_tokens(
    serialized: Mapping[str, object],
    metadata: Mapping[str, object],
    invocation_params: Mapping[str, object],
) -> int:
    kwargs_map = _as_str_mapping(serialized.get("kwargs"))
    for candidate in (
        invocation_params.get("max_tokens"),
        invocation_params.get("max_output_tokens"),
        metadata.get("max_tokens"),
        metadata.get("ls_max_tokens"),
        kwargs_map.get("max_tokens"),
        kwargs_map.get("max_output_tokens"),
    ):
        parsed = _coerce_non_negative_int(candidate)
        if parsed is not None and parsed > 0:
            return parsed
    return _DEFAULT_MAX_OUTPUT_TOKENS


def _is_cached_generation(gen: Generation) -> bool:
    gen_info = _as_str_mapping(gen.generation_info)
    if gen_info.get(CACHE_HIT_FLAG) is True:
        return True
    if isinstance(gen, ChatGeneration) and isinstance(gen.message, AIMessage):
        usage_map = _as_str_mapping(gen.message.usage_metadata)
        total_cost = usage_map.get("total_cost")
        if isinstance(total_cost, int | float) and not isinstance(total_cost, bool):
            return total_cost == 0
    return False


def _extract_tokens_and_reported_cost(response: LLMResult) -> tuple[int, int, float | None]:
    """Read actual ``(input_tokens, output_tokens, reported_cost_usd)`` from an ``LLMResult``.

    ``langchain-openrouter`` automatically populates ``AIMessage.response_metadata["cost"]``
    (USD float) alongside ``cost_details``. Providers that do not report cost return ``None``
    so ``CostMeter`` falls back to ``PriceBook``.
    """
    input_tokens = 0
    output_tokens = 0
    reported_cost: float | None = None

    for gen_list in response.generations:
        for gen in gen_list:
            if isinstance(gen, ChatGeneration) and isinstance(gen.message, AIMessage):
                usage_meta = _as_str_mapping(gen.message.usage_metadata)
                resp_meta = _as_str_mapping(gen.message.response_metadata)

                input_tokens += _coerce_non_negative_int(usage_meta.get("input_tokens")) or 0
                output_tokens += _coerce_non_negative_int(usage_meta.get("output_tokens")) or 0

                parsed_cost = _coerce_non_negative_float(resp_meta.get("cost"))
                if parsed_cost is not None:
                    reported_cost = (reported_cost or 0.0) + parsed_cost

    return input_tokens, output_tokens, reported_cost


@dataclass(frozen=True)
class _PendingCall:
    provider: str
    model: str
    max_tokens: int


class CostMeterCallback(BaseCallbackHandler):
    """LangChain callback enforcing pre-call caps and recording post-call usage.

    ``raise_error = True`` is mandatory: LangChain swallows exceptions raised by
    callbacks by default, which would silently disable budget enforcement.
    """

    raise_error: bool = True

    def __init__(self, meter: CostMeter) -> None:
        super().__init__()
        self._meter = meter
        self._pending: dict[UUID, _PendingCall] = {}
        self._pending_lock = threading.Lock()

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        del parent_run_id, tags
        serialized_map = _as_str_mapping(serialized)
        metadata_map = _as_str_mapping(metadata)
        invocation_params = _as_str_mapping(kwargs.get("invocation_params"))

        provider, model_name = _extract_provider_and_model(
            serialized_map,
            metadata_map,
            invocation_params,
        )
        max_tokens = _extract_max_tokens(serialized_map, metadata_map, invocation_params)
        estimated_in = sum(
            estimate_input_tokens(batch, model=self._meter.token_model) for batch in messages
        )
        batch_count = max(1, len(messages))
        worst_case_out = max_tokens * batch_count

        with self._pending_lock:
            self._pending[run_id] = _PendingCall(
                provider=provider,
                model=model_name,
                max_tokens=worst_case_out,
            )

        try:
            self._meter.check_budget(
                provider=provider,
                model=model_name,
                estimated_input_tokens=estimated_in,
                max_output_tokens=worst_case_out,
            )
        except Exception:
            with self._pending_lock:
                self._pending.pop(run_id, None)
            raise

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        del parent_run_id, tags, kwargs
        with self._pending_lock:
            pending = self._pending.pop(run_id, None)

        all_generations = [gen for batch in response.generations for gen in batch]
        if all_generations and all(_is_cached_generation(gen) for gen in all_generations):
            self._meter.record_cache_hit()
            return

        provider = pending.provider if pending is not None else "unknown"
        model_name = pending.model if pending is not None else "unknown"
        input_tokens, output_tokens, reported_cost = _extract_tokens_and_reported_cost(response)
        self._meter.record_usage(
            provider=provider,
            model=model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            reported_cost_usd=reported_cost,
        )

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        del error, parent_run_id, tags, kwargs
        with self._pending_lock:
            self._pending.pop(run_id, None)


class CostMeter:
    """Thread- and async-safe per-run accumulator for LLM spend and token caps."""

    def __init__(
        self,
        *,
        cap_usd: float,
        max_tokens: int,
        price_book: PriceBook,
        token_model: BaseChatModel | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._cap_usd = cap_usd
        self._max_tokens = max_tokens
        self._price_book = price_book
        self._token_model = token_model

        self._spent_usd: float = 0.0
        self._input_tokens: int = 0
        self._output_tokens: int = 0
        self._call_count: int = 0
        self._cache_hits: int = 0
        self._callback = CostMeterCallback(self)

    @classmethod
    def for_run(
        cls,
        settings: Settings,
        limits: LimitsConfig,
        price_book: PriceBook,
        *,
        token_model: BaseChatModel | None = None,
    ) -> Self:
        """Create a fresh ``CostMeter`` using the active profile's per-claim limits."""
        return cls(
            cap_usd=limits.max_cost_usd_per_claim.for_profile(settings.llm.profile),
            max_tokens=limits.max_tokens_per_claim,
            price_book=price_book,
            token_model=token_model,
        )

    @property
    def callback(self) -> CostMeterCallback:
        """LangChain callback handler wired to this meter."""
        return self._callback

    @property
    def token_model(self) -> BaseChatModel | None:
        """Optional ``BaseChatModel`` used for model-specific input token estimation."""
        return self._token_model

    @property
    def cap_usd(self) -> float:
        return self._cap_usd

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    @property
    def spent_usd(self) -> float:
        with self._lock:
            return self._spent_usd

    @property
    def input_tokens(self) -> int:
        with self._lock:
            return self._input_tokens

    @property
    def output_tokens(self) -> int:
        with self._lock:
            return self._output_tokens

    @property
    def total_tokens(self) -> int:
        with self._lock:
            return self._input_tokens + self._output_tokens

    @property
    def call_count(self) -> int:
        with self._lock:
            return self._call_count

    @property
    def cache_hits(self) -> int:
        with self._lock:
            return self._cache_hits

    def check_budget(
        self,
        *,
        provider: str,
        model: str,
        estimated_input_tokens: int,
        max_output_tokens: int,
    ) -> None:
        """Raise ``BudgetExceededError`` if the projected call would exceed cost or token caps."""
        model_label = f"{provider}:{model}"
        price = self._price_book.price_for_parts(provider, model)

        with self._lock:
            used_tokens = self._input_tokens + self._output_tokens
            projected_tokens = used_tokens + estimated_input_tokens + max_output_tokens
            if projected_tokens > self._max_tokens:
                msg = (
                    f"Projected token usage ({projected_tokens}) for {model_label} exceeds "
                    f"per-claim limit ({self._max_tokens})."
                )
                raise BudgetExceededError(
                    msg,
                    details={
                        "reason": "max_tokens",
                        "spent_usd": self._spent_usd,
                        "projected_usd": self._spent_usd,
                        "cap_usd": self._cap_usd,
                        "used_tokens": used_tokens,
                        "projected_tokens": projected_tokens,
                        "max_tokens": self._max_tokens,
                        "model": model_label,
                    },
                )

            if price is not None:
                projected_call_usd = price.cost_usd(estimated_input_tokens, max_output_tokens)
                projected_usd = self._spent_usd + projected_call_usd
                if projected_usd > self._cap_usd:
                    msg = (
                        f"Projected spend (${projected_usd:.6f}) for {model_label} exceeds "
                        f"per-claim cap (${self._cap_usd:.6f}; spent ${self._spent_usd:.6f})."
                    )
                    raise BudgetExceededError(
                        msg,
                        details={
                            "spent_usd": self._spent_usd,
                            "projected_usd": projected_usd,
                            "cap_usd": self._cap_usd,
                            "model": model_label,
                        },
                    )
                return

            spent_snapshot = self._spent_usd

        _log.warning("cost.unknown_model_price", model=model_label)
        if spent_snapshot >= self._cap_usd:
            msg = (
                f"Spend (${spent_snapshot:.6f}) has reached cap (${self._cap_usd:.6f}) "
                f"and price for {model_label} is unknown."
            )
            raise BudgetExceededError(
                msg,
                details={
                    "spent_usd": spent_snapshot,
                    "projected_usd": spent_snapshot,
                    "cap_usd": self._cap_usd,
                    "model": model_label,
                },
            )

    def record_cache_hit(self) -> None:
        """Record a cache hit at $0 cost and 0 billed tokens."""
        with self._lock:
            self._cache_hits += 1

    def record_usage(
        self,
        *,
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        reported_cost_usd: float | None = None,
    ) -> float:
        """Record actual usage from a completed LLM call and return its USD cost."""
        model_label = f"{provider}:{model}"
        if reported_cost_usd is not None and provider not in {"google", "stub"}:
            call_cost = reported_cost_usd
        else:
            price = self._price_book.price_for_parts(provider, model)
            if price is not None:
                call_cost = price.cost_usd(input_tokens, output_tokens)
            else:
                _log.warning("cost.unknown_model_price_post_call", model=model_label)
                call_cost = 0.0

        with self._lock:
            self._spent_usd += call_cost
            self._input_tokens += max(0, input_tokens)
            self._output_tokens += max(0, output_tokens)
            self._call_count += 1
        return call_cost

    def summary(self) -> dict[str, int | float]:
        """Return a JSON-safe telemetry dictionary for logs and ``RunEvent.budget``."""
        with self._lock:
            return {
                "spent_usd": round(self._spent_usd, 8),
                "cap_usd": self._cap_usd,
                "input_tokens": self._input_tokens,
                "output_tokens": self._output_tokens,
                "total_tokens": self._input_tokens + self._output_tokens,
                "max_tokens": self._max_tokens,
                "call_count": self._call_count,
                "cache_hits": self._cache_hits,
            }
