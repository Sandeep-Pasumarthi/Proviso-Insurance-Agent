"""Profile-driven factory for Proviso chat models and embeddings."""

from typing import Any

import httpx
from google.genai.errors import APIError as GoogleAPIError
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_openrouter import ChatOpenRouter
from openrouter.errors import OpenRouterError
from pydantic import SecretStr

from proviso.config import (
    LimitsConfig,
    ModelRef,
    ModelsConfig,
    ProfileName,
    RoleModel,
    Settings,
    get_settings,
    load_limits_config,
    load_models_config,
)
from proviso.errors import ConfigError, ExternalServiceError
from proviso.llm.stub import StubChatModel

# Honest return type: wrapping a BaseChatModel with .with_retry() and
# .with_fallbacks() produces a RunnableRetry / RunnableWithFallbacks, which is
# a Runnable[LanguageModelInput, AIMessage], NOT a BaseChatModel subclass.
ChatRunnable = Runnable[LanguageModelInput, AIMessage]

# Provider, transport, and external-service exceptions eligible for fallback to
# the next configured model (including 4xx such as an unavailable model).
# Deliberately excludes BudgetExceededError, ConfigError, RunLimitExceededError,
# RuntimeError, and broad OSError so budget/config stops and bugs fail fast.
FALLBACK_EXCEPTIONS: tuple[type[BaseException], ...] = (
    TimeoutError,
    ConnectionError,
    httpx.HTTPError,
    ExternalServiceError,
    OpenRouterError,
    GoogleAPIError,
)


def _is_transient_status(status: int | None) -> bool:
    return status is not None and (status == 429 or status >= 500)


def is_fallback_error(exc: BaseException) -> bool:
    """Return True when ``exc`` should trigger fallback to the next configured model."""
    return isinstance(exc, FALLBACK_EXCEPTIONS)


def is_retryable_error(exc: BaseException) -> bool:
    """Return True only for transient errors worth retrying on the same model.

    Retries timeouts, connection/transport errors, HTTP 429 (rate limit), and
    HTTP 5xx (upstream server errors). Non-transient 4xx errors (such as 400,
    401, or 404) are not retried on the same model—they fail fast to fallbacks.
    """
    if isinstance(exc, TimeoutError | ConnectionError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return _is_transient_status(exc.response.status_code)
    if isinstance(exc, OpenRouterError):
        return _is_transient_status(exc.status_code)
    if isinstance(exc, GoogleAPIError):
        return _is_transient_status(exc.code)
    return isinstance(exc, httpx.HTTPError)


def _require_secret(secret: SecretStr | None, env_var: str, role: str) -> SecretStr:
    if secret is None or not secret.get_secret_value().strip():
        msg = (
            f"Missing required environment variable {env_var} to build LLM for role {role!r} "
            "in live mode. Set it in your environment or .env file, or set "
            "PROVISO_LLM__MODE=stub to work offline."
        )
        raise ConfigError(msg)
    return secret


def _build_single_model(
    ref: ModelRef,
    *,
    role: str,
    role_cfg: RoleModel,
    profile_name: ProfileName,
    settings: Settings,
    limits: LimitsConfig,
) -> BaseChatModel:
    tags = [f"role:{role}", f"profile:{profile_name}"]
    metadata: dict[str, Any] = {
        "role": role,
        "provider": ref.provider,
        "model": ref.model,
        "profile": profile_name,
        "max_tokens": role_cfg.max_tokens,
    }

    if ref.provider == "openrouter":
        api_key = _require_secret(settings.openrouter.api_key, "PROVISO_OPENROUTER__API_KEY", role)
        openrouter_kwargs: dict[str, Any] = {
            "model": ref.model,
            # ChatOpenRouter aliases: api_key -> openrouter_api_key (SecretStr),
            # base_url -> openrouter_api_base, timeout -> request_timeout (ms -> SDK timeout_ms).
            "api_key": api_key,
            "base_url": str(settings.openrouter.base_url).rstrip("/"),
            "temperature": role_cfg.temperature,
            "max_tokens": role_cfg.max_tokens,
            "timeout": limits.llm_call_timeout_s * 1000,
            # Disable built-in SDK retries so LangChain's .with_retry() applies one
            # uniform exponential-backoff-with-jitter policy and never retries BudgetExceededError.
            "max_retries": 0,
            "tags": tags,
            "metadata": metadata,
        }
        if settings.openrouter.app_url is not None:
            openrouter_kwargs["app_url"] = str(settings.openrouter.app_url)
        if settings.openrouter.app_title is not None:
            openrouter_kwargs["app_title"] = settings.openrouter.app_title
        return ChatOpenRouter(**openrouter_kwargs)

    api_key = _require_secret(settings.google.api_key, "PROVISO_GOOGLE__API_KEY", role)
    return ChatGoogleGenerativeAI(
        model=ref.model,
        api_key=api_key,
        temperature=role_cfg.temperature,
        max_output_tokens=role_cfg.max_tokens,
        timeout=float(limits.llm_call_timeout_s),
        max_retries=0,
        tags=tags,
        metadata=metadata,
    )


def _wrap_with_retry(model: BaseChatModel, limits: LimitsConfig) -> ChatRunnable:
    return model.with_retry(
        retry_if_exception_type=is_retryable_error,
        wait_exponential_jitter=True,
        stop_after_attempt=limits.llm_max_retries + 1,
    )


def _resolve_role(models_config: ModelsConfig, profile_name: ProfileName, role: str) -> RoleModel:
    profile = models_config.profile(profile_name)
    role_map = dict(profile.role_items())
    if role not in role_map:
        available = ", ".join(role_map)
        msg = (
            f"Unknown LLM role {role!r} for profile {profile_name!r} "
            f"(available roles: {available})."
        )
        raise ConfigError(msg)
    return role_map[role]


def get_chat_model(role: str, *, settings: Settings | None = None) -> ChatRunnable:
    """Build a configured chat runnable for ``role`` from the active profile.

    Clients are constructed per call (cheap and stateless, avoiding stale state
    across profile switches or tests); shared HTTP connection pooling is added
    in M6 for high-concurrency workers.

    In ``PROVISO_LLM__MODE=stub`` mode, returns a ``StubChatModel`` directly and
    never instantiates any provider SDK or reads API keys.
    """
    active_settings = settings if settings is not None else get_settings()
    models_config = load_models_config(active_settings.llm.config_dir)
    role_cfg = _resolve_role(models_config, active_settings.llm.profile, role)

    if active_settings.llm.mode == "stub":
        return StubChatModel(
            role=role,
            model_name=f"stub:{role}",
            provider_name="stub",
            max_tokens=role_cfg.max_tokens,
            tags=[f"role:{role}", f"profile:{active_settings.llm.profile}"],
            metadata={
                "role": role,
                "provider": "stub",
                "model": f"stub:{role}",
                "profile": active_settings.llm.profile,
                "max_tokens": role_cfg.max_tokens,
            },
        )

    limits = load_limits_config(active_settings.llm.config_dir)
    primary = _wrap_with_retry(
        _build_single_model(
            role_cfg.primary,
            role=role,
            role_cfg=role_cfg,
            profile_name=active_settings.llm.profile,
            settings=active_settings,
            limits=limits,
        ),
        limits,
    )

    if not role_cfg.fallbacks:
        return primary

    fallback_models: list[ChatRunnable] = [
        _wrap_with_retry(
            _build_single_model(
                fallback_ref,
                role=role,
                role_cfg=role_cfg,
                profile_name=active_settings.llm.profile,
                settings=active_settings,
                limits=limits,
            ),
            limits,
        )
        for fallback_ref in role_cfg.fallbacks
    ]
    return primary.with_fallbacks(fallback_models, exceptions_to_handle=FALLBACK_EXCEPTIONS)


def get_embeddings(*, settings: Settings | None = None) -> Embeddings:
    """Build the shared ``gemini-embedding-2`` embeddings client (or offline fake in stub mode).

    Embedding cost metering (including batch API accounting) arrives in M2 when
    bulk corpus ingestion is implemented.
    """
    active_settings = settings if settings is not None else get_settings()
    models_config = load_models_config(active_settings.llm.config_dir)
    emb_cfg = models_config.embeddings

    if active_settings.llm.mode == "stub":
        return DeterministicFakeEmbedding(size=emb_cfg.output_dimensionality)

    api_key = _require_secret(
        active_settings.google.api_key,
        "PROVISO_GOOGLE__API_KEY",
        "embeddings",
    )
    return GoogleGenerativeAIEmbeddings(
        model=emb_cfg.model,
        api_key=api_key,
        output_dimensionality=emb_cfg.output_dimensionality,
    )
