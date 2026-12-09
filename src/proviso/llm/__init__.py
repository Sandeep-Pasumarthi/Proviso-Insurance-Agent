"""LLM gateway: provider factory, pricing, cost meter, caching, structured output, and stub mode."""

from proviso.llm.cache import (
    CACHE_HIT_FLAG,
    SQLiteCache,
    configure_llm_cache,
    disable_llm_cache,
    enable_llm_cache,
)
from proviso.llm.cost import CostMeter, CostMeterCallback, estimate_input_tokens
from proviso.llm.factory import (
    FALLBACK_EXCEPTIONS,
    ChatRunnable,
    get_chat_model,
    get_embeddings,
    is_fallback_error,
    is_retryable_error,
)
from proviso.llm.pricing import (
    ModelPrice,
    PriceBook,
    get_price_book,
    parse_openrouter_models_payload,
    reset_price_book_cache,
)
from proviso.llm.structured import invoke_structured, invoke_structured_sync
from proviso.llm.stub import (
    StubChatModel,
    clear_stub_registry,
    get_stub_example,
    register_stub,
    unregister_stub,
)

__all__ = [
    "CACHE_HIT_FLAG",
    "FALLBACK_EXCEPTIONS",
    "ChatRunnable",
    "CostMeter",
    "CostMeterCallback",
    "ModelPrice",
    "PriceBook",
    "SQLiteCache",
    "StubChatModel",
    "clear_stub_registry",
    "configure_llm_cache",
    "disable_llm_cache",
    "enable_llm_cache",
    "estimate_input_tokens",
    "get_chat_model",
    "get_embeddings",
    "get_price_book",
    "get_stub_example",
    "invoke_structured",
    "invoke_structured_sync",
    "is_fallback_error",
    "is_retryable_error",
    "parse_openrouter_models_payload",
    "register_stub",
    "reset_price_book_cache",
    "unregister_stub",
]
