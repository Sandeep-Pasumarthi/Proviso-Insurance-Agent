"""Offline unit tests for ``proviso.llm.factory``."""

from pathlib import Path
from typing import Any

import httpx
import pytest
from google.genai.errors import APIError as GoogleAPIError
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableWithFallbacks
from langchain_core.runnables.retry import RunnableRetry
from openrouter.errors import OpenRouterError
from pydantic import SecretStr

from proviso.config import LimitsConfig, Settings, load_settings
from proviso.errors import (
    BudgetExceededError,
    ConfigError,
    ExternalServiceError,
    RunLimitExceededError,
)
from proviso.llm import (
    ChatRunnable,
    StubChatModel,
    factory,
    get_chat_model,
    get_embeddings,
    is_fallback_error,
    is_retryable_error,
)

REPO_CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


class _RecordingChatModel(BaseChatModel):
    """Test double that records constructor kwargs and can simulate failures."""

    provider_tag: str
    init_kwargs: dict[str, Any]
    fail_with: BaseException | None = None
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return f"recording-{self.provider_tag}"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del messages, stop, run_manager, kwargs
        self.calls += 1
        if self.fail_with is not None:
            raise self.fail_with
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=f"ok:{self.provider_tag}"))]
        )


def _live_settings(
    monkeypatch: pytest.MonkeyPatch,
    *,
    profile: str = "dev",
    include_openrouter: bool = True,
    include_google: bool = True,
) -> Settings:
    monkeypatch.setenv("PROVISO_LLM__MODE", "live")
    monkeypatch.setenv("PROVISO_LLM__PROFILE", profile)
    monkeypatch.setenv("PROVISO_LLM__CONFIG_DIR", str(REPO_CONFIG_DIR))
    if include_openrouter:
        monkeypatch.setenv("PROVISO_OPENROUTER__API_KEY", "or-factory-test-12345")
        monkeypatch.setenv("PROVISO_OPENROUTER__APP_URL", "https://proviso.example.com")
        monkeypatch.setenv("PROVISO_OPENROUTER__APP_TITLE", "Proviso Dev")
    if include_google:
        monkeypatch.setenv("PROVISO_GOOGLE__API_KEY", "google-factory-test-12345")
    return load_settings(_env_file=None)


def _openrouter_error(status_code: int) -> OpenRouterError:
    req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    return OpenRouterError(f"HTTP {status_code}", httpx.Response(status_code, request=req))


def _google_error(status_code: int) -> GoogleAPIError:
    return GoogleAPIError(status_code, {"error": {"message": f"HTTP {status_code}"}})


def _httpx_status_error(status_code: int) -> httpx.HTTPStatusError:
    req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    resp = httpx.Response(status_code, request=req)
    return httpx.HTTPStatusError(f"HTTP {status_code}", request=req, response=resp)


def test_retry_and_fallback_predicates_split_transient_from_4xx_and_halts() -> None:
    req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")

    # Transient errors: retried on the same model AND fall back if retries exhaust.
    transient_errors: list[BaseException] = [
        TimeoutError("timed out"),
        ConnectionError("connection reset"),
        httpx.ConnectError("offline", request=req),
        _httpx_status_error(429),
        _httpx_status_error(503),
        _openrouter_error(429),
        _openrouter_error(502),
        _google_error(429),
        _google_error(503),
    ]
    for exc in transient_errors:
        assert is_retryable_error(exc) is True, f"Expected retry for {exc!r}"
        assert is_fallback_error(exc) is True, f"Expected fallback for {exc!r}"

    # Non-transient provider 4xx & domain service errors: NOT retried, DO fall back.
    fallback_only_errors: list[BaseException] = [
        _httpx_status_error(401),
        _openrouter_error(401),
        _openrouter_error(404),
        _google_error(400),
        _google_error(401),
        ExternalServiceError("upstream rejected", service="openrouter"),
    ]
    for exc in fallback_only_errors:
        assert is_retryable_error(exc) is False, f"Expected no retry for {exc!r}"
        assert is_fallback_error(exc) is True, f"Expected fallback for {exc!r}"

    # Halts and programming bugs: NEVER retried and NEVER fall back.
    non_recoverable: list[BaseException] = [
        BudgetExceededError("cap reached"),
        ConfigError("bad config"),
        RunLimitExceededError("max_steps", 10, 11),
        RuntimeError("bug"),
        OSError("disk error"),
    ]
    for exc in non_recoverable:
        assert is_retryable_error(exc) is False, f"Expected no retry for {exc!r}"
        assert is_fallback_error(exc) is False, f"Expected no fallback for {exc!r}"


def test_factory_wires_openrouter_and_google_parameters_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: list[_RecordingChatModel] = []

    def _fake_openrouter(**kwargs: Any) -> _RecordingChatModel:
        instance = _RecordingChatModel(
            provider_tag="openrouter",
            init_kwargs=dict(kwargs),
            tags=kwargs.get("tags"),
            metadata=kwargs.get("metadata"),
        )
        built.append(instance)
        return instance

    def _fake_google(**kwargs: Any) -> _RecordingChatModel:
        instance = _RecordingChatModel(
            provider_tag="google",
            init_kwargs=dict(kwargs),
            tags=kwargs.get("tags"),
            metadata=kwargs.get("metadata"),
        )
        built.append(instance)
        return instance

    monkeypatch.setattr(factory, "ChatOpenRouter", _fake_openrouter)
    monkeypatch.setattr(factory, "ChatGoogleGenerativeAI", _fake_google)

    settings = _live_settings(monkeypatch, profile="final")
    # In `final`, `verifier` primary is `google:gemini-4-hydrogen` and fallback is
    # `openrouter:openai/gpt-6.2-sol`.
    runnable = get_chat_model("verifier", settings=settings)

    assert isinstance(runnable, RunnableWithFallbacks)
    assert len(built) == 2

    primary_retry = runnable.runnable
    assert isinstance(primary_retry, RunnableRetry)
    assert primary_retry.wait_exponential_jitter is True
    assert primary_retry.max_attempt_number == 4  # 1 initial + 3 retries

    primary = primary_retry.bound
    assert isinstance(primary, _RecordingChatModel)
    assert primary.provider_tag == "google"
    assert primary.init_kwargs["model"] == "gemini-4-hydrogen"
    assert isinstance(primary.init_kwargs["api_key"], SecretStr)
    assert primary.init_kwargs["temperature"] == 0.0
    assert primary.init_kwargs["max_output_tokens"] == 2048
    assert primary.init_kwargs["timeout"] == 60.0
    assert primary.init_kwargs["max_retries"] == 0
    assert primary.tags == ["role:verifier", "profile:final"]
    assert primary.metadata is not None
    assert primary.metadata["role"] == "verifier"
    assert primary.metadata["provider"] == "google"
    assert primary.metadata["model"] == "gemini-4-hydrogen"

    assert len(runnable.fallbacks) == 1
    fallback_retry = runnable.fallbacks[0]
    assert isinstance(fallback_retry, RunnableRetry)
    fallback = fallback_retry.bound
    assert isinstance(fallback, _RecordingChatModel)
    assert fallback.provider_tag == "openrouter"
    assert fallback.init_kwargs["model"] == "openai/gpt-6.2-sol"
    assert fallback.init_kwargs["base_url"] == "https://openrouter.ai/api/v1"
    assert fallback.init_kwargs["app_url"] == "https://proviso.example.com/"
    assert fallback.init_kwargs["app_title"] == "Proviso Dev"
    assert fallback.init_kwargs["max_tokens"] == 2048
    assert fallback.init_kwargs["timeout"] == 60_000
    assert fallback.init_kwargs["max_retries"] == 0


def test_budget_exceeded_never_triggers_fallback_or_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[_RecordingChatModel] = []

    def _fake_openrouter(**kwargs: Any) -> _RecordingChatModel:
        fail_exc = (
            BudgetExceededError("cap reached", details={"spent_usd": 0.05})
            if len(created) == 0
            else None
        )
        instance = _RecordingChatModel(
            provider_tag="openrouter",
            init_kwargs=dict(kwargs),
            fail_with=fail_exc,
        )
        created.append(instance)
        return instance

    monkeypatch.setattr(factory, "ChatOpenRouter", _fake_openrouter)
    settings = _live_settings(monkeypatch, profile="dev")

    runnable = get_chat_model("intake", settings=settings)
    with pytest.raises(BudgetExceededError, match="cap reached"):
        runnable.invoke([HumanMessage(content="ping")])

    # Primary attempted once (no retry); fallback never invoked.
    assert created[0].calls == 1
    assert created[1].calls == 0


def test_401_is_not_retried_but_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[_RecordingChatModel] = []

    def _fake_openrouter(**kwargs: Any) -> _RecordingChatModel:
        fail_exc = _openrouter_error(401) if len(created) == 0 else None
        instance = _RecordingChatModel(
            provider_tag="openrouter",
            init_kwargs=dict(kwargs),
            fail_with=fail_exc,
        )
        created.append(instance)
        return instance

    def _fast_retry(model: BaseChatModel, _limits: LimitsConfig) -> ChatRunnable:
        return model.with_retry(
            retry_if_exception_type=is_retryable_error,
            wait_exponential_jitter=False,
            stop_after_attempt=3,
        )

    monkeypatch.setattr(factory, "ChatOpenRouter", _fake_openrouter)
    monkeypatch.setattr(factory, "_wrap_with_retry", _fast_retry)
    settings = _live_settings(monkeypatch, profile="dev")

    runnable = get_chat_model("intake", settings=settings)
    result = runnable.invoke([HumanMessage(content="ping")])

    assert result.content == "ok:openrouter"
    # 401 is not retried on primary (1 attempt only), then immediately falls back.
    assert created[0].calls == 1
    assert created[1].calls == 1


def test_transient_429_is_retried_then_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[_RecordingChatModel] = []

    def _fake_openrouter(**kwargs: Any) -> _RecordingChatModel:
        fail_exc = _openrouter_error(429) if len(created) == 0 else None
        instance = _RecordingChatModel(
            provider_tag="openrouter",
            init_kwargs=dict(kwargs),
            fail_with=fail_exc,
        )
        created.append(instance)
        return instance

    def _fast_retry(model: BaseChatModel, _limits: LimitsConfig) -> ChatRunnable:
        return model.with_retry(
            retry_if_exception_type=is_retryable_error,
            wait_exponential_jitter=False,
            stop_after_attempt=2,
        )

    monkeypatch.setattr(factory, "ChatOpenRouter", _fake_openrouter)
    monkeypatch.setattr(factory, "_wrap_with_retry", _fast_retry)
    settings = _live_settings(monkeypatch, profile="dev")

    runnable = get_chat_model("intake", settings=settings)
    result = runnable.invoke([HumanMessage(content="ping")])

    assert result.content == "ok:openrouter"
    assert created[0].calls == 2
    assert created[1].calls == 1


def test_runtime_error_is_never_retried_or_hidden_by_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[_RecordingChatModel] = []

    def _fake_openrouter(**kwargs: Any) -> _RecordingChatModel:
        fail_exc = RuntimeError("programming bug") if len(created) == 0 else None
        instance = _RecordingChatModel(
            provider_tag="openrouter",
            init_kwargs=dict(kwargs),
            fail_with=fail_exc,
        )
        created.append(instance)
        return instance

    monkeypatch.setattr(factory, "ChatOpenRouter", _fake_openrouter)
    settings = _live_settings(monkeypatch, profile="dev")

    runnable = get_chat_model("intake", settings=settings)
    with pytest.raises(RuntimeError, match="programming bug"):
        runnable.invoke([HumanMessage(content="ping")])

    assert created[0].calls == 1
    assert created[1].calls == 0


def test_stub_mode_never_constructs_real_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    def _must_not_call(*_args: Any, **_kwargs: Any) -> Any:
        msg = "Real provider client must never be constructed in stub mode."
        raise AssertionError(msg)

    monkeypatch.setattr(factory, "ChatOpenRouter", _must_not_call)
    monkeypatch.setattr(factory, "ChatGoogleGenerativeAI", _must_not_call)
    monkeypatch.setattr(factory, "GoogleGenerativeAIEmbeddings", _must_not_call)
    monkeypatch.setenv("PROVISO_LLM__CONFIG_DIR", str(REPO_CONFIG_DIR))

    settings = load_settings(_env_file=None)
    model = get_chat_model("intake", settings=settings)
    assert isinstance(model, StubChatModel)
    assert model.tags == ["role:intake", "profile:dev"]
    assert model.metadata is not None
    assert model.metadata["provider"] == "stub"

    embeddings = get_embeddings(settings=settings)
    assert isinstance(embeddings, DeterministicFakeEmbedding)
    vec1 = embeddings.embed_query("cataract waiting period")
    vec2 = embeddings.embed_query("cataract waiting period")
    assert len(vec1) == 1024
    assert vec1 == vec2


def test_live_embeddings_wires_google_model_and_dimensionality(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def _fake_google_embeddings(**kwargs: Any) -> DeterministicFakeEmbedding:
        captured.update(kwargs)
        return DeterministicFakeEmbedding(size=int(kwargs["output_dimensionality"]))

    monkeypatch.setattr(factory, "GoogleGenerativeAIEmbeddings", _fake_google_embeddings)
    settings = _live_settings(monkeypatch, profile="dev")

    emb = get_embeddings(settings=settings)
    assert isinstance(emb, DeterministicFakeEmbedding)
    assert captured["model"] == "gemini-embedding-2"
    assert captured["output_dimensionality"] == 1024
    assert isinstance(captured["api_key"], SecretStr)


def test_unknown_role_raises_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROVISO_LLM__CONFIG_DIR", str(REPO_CONFIG_DIR))
    settings = load_settings(_env_file=None)

    with pytest.raises(ConfigError, match="Unknown LLM role 'nonexistent'"):
        get_chat_model("nonexistent", settings=settings)


def test_live_mode_missing_provider_key_raises_config_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _live_settings(monkeypatch, profile="dev", include_openrouter=False)

    with pytest.raises(ConfigError, match="PROVISO_OPENROUTER__API_KEY"):
        get_chat_model("intake", settings=settings)
