"""Unit tests for Langfuse client initialization, callback wiring, and shutdown."""

from collections.abc import Iterator

import pytest
import structlog
from langchain_core.callbacks import BaseCallbackHandler

from proviso import __version__
from proviso.config import load_settings
from proviso.observability import tracing
from proviso.observability.tracing import (
    get_langchain_callbacks,
    get_langfuse,
    reset_tracing_cache,
    shutdown_tracing,
)


class _FakeLangfuse:
    def __init__(
        self,
        *,
        public_key: str,
        secret_key: str,
        base_url: str,
        environment: str,
        release: str,
    ) -> None:
        self.public_key = public_key
        self.secret_key = secret_key
        self.base_url = base_url
        self.environment = environment
        self.release = release
        self.flushed = False
        self.shut_down = False
        self.fail_on_flush = False

    def flush(self) -> None:
        if self.fail_on_flush:
            raise RuntimeError("network unreachable")
        self.flushed = True

    def shutdown(self) -> None:
        self.shut_down = True


class _FakeCallbackHandler(BaseCallbackHandler):
    def __init__(self, *, public_key: str | None = None) -> None:
        super().__init__()
        self.public_key = public_key


@pytest.fixture(autouse=True)
def clean_tracing_cache() -> Iterator[None]:
    """Reset the module-level Langfuse cache before and after every test."""
    reset_tracing_cache()
    yield
    reset_tracing_cache()


def test_tracing_disabled_when_keys_are_absent() -> None:
    settings = load_settings(_env_file=None)

    with structlog.testing.capture_logs() as captured:
        assert get_langfuse(settings) is None
        assert get_langchain_callbacks(settings) == []
        # Second call hits cache and does not spam the INFO log.
        assert get_langfuse(settings) is None

    assert len(captured) == 1
    assert captured[0]["event"] == "langfuse disabled: no keys"
    assert captured[0]["log_level"] == "info"


@pytest.mark.parametrize(
    ("pub_val", "sec_val"),
    [
        ("pk-lf-replace-me", "sk-lf-replace-me"),
        ("pk-lf-replace-12345", "sk-lf-real-looking-999"),
        ("pk-lf-real-looking-999", "sk-lf-replace-12345"),
        ("pk-lf-custom-replace-me", "sk-lf-real-looking-999"),
    ],
)
def test_placeholder_keys_disable_tracing_with_warning(
    monkeypatch: pytest.MonkeyPatch,
    pub_val: str,
    sec_val: str,
) -> None:
    monkeypatch.setenv("PROVISO_LANGFUSE__PUBLIC_KEY", pub_val)
    monkeypatch.setenv("PROVISO_LANGFUSE__SECRET_KEY", sec_val)
    settings = load_settings(_env_file=None)

    with structlog.testing.capture_logs() as captured:
        assert get_langfuse(settings) is None
        assert get_langchain_callbacks(settings) == []

    assert len(captured) == 1
    assert captured[0]["event"] == "langfuse disabled: placeholder keys detected"
    assert captured[0]["log_level"] == "warning"
    assert pub_val not in repr(captured)
    assert sec_val not in repr(captured)


def test_valid_keys_build_cached_client_and_langchain_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[_FakeLangfuse] = []

    def _build_fake_langfuse(
        *,
        public_key: str,
        secret_key: str,
        base_url: str,
        environment: str,
        release: str,
    ) -> _FakeLangfuse:
        client = _FakeLangfuse(
            public_key=public_key,
            secret_key=secret_key,
            base_url=base_url,
            environment=environment,
            release=release,
        )
        created.append(client)
        return client

    monkeypatch.setattr(tracing, "Langfuse", _build_fake_langfuse)
    monkeypatch.setattr(tracing, "CallbackHandler", _FakeCallbackHandler)

    dummy_pk = "pk-lf-test-111111"
    dummy_sk = "sk-lf-test-222222"
    monkeypatch.setenv("PROVISO_LANGFUSE__PUBLIC_KEY", dummy_pk)
    monkeypatch.setenv("PROVISO_LANGFUSE__SECRET_KEY", dummy_sk)
    monkeypatch.setenv("PROVISO_LANGFUSE__HOST", "https://us.cloud.langfuse.com")
    # Tracing stays enabled in stub mode when keys are provided.
    monkeypatch.setenv("PROVISO_LLM__MODE", "stub")
    settings = load_settings(_env_file=None)

    client_first = get_langfuse(settings)
    client_second = get_langfuse(settings)

    assert client_first is not None
    assert client_first is client_second
    assert len(created) == 1
    assert created[0].public_key == dummy_pk
    assert created[0].secret_key == dummy_sk
    assert created[0].base_url == "https://us.cloud.langfuse.com"
    assert created[0].environment == "local"
    assert created[0].release == __version__

    callbacks = get_langchain_callbacks(settings)
    assert len(callbacks) == 1
    assert isinstance(callbacks[0], _FakeCallbackHandler)
    assert callbacks[0].public_key == dummy_pk

    shutdown_tracing()
    assert created[0].flushed is True
    assert created[0].shut_down is True


def test_langfuse_client_tags_configured_environment_and_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[_FakeLangfuse] = []

    def _build_fake_langfuse(
        *,
        public_key: str,
        secret_key: str,
        base_url: str,
        environment: str,
        release: str,
    ) -> _FakeLangfuse:
        client = _FakeLangfuse(
            public_key=public_key,
            secret_key=secret_key,
            base_url=base_url,
            environment=environment,
            release=release,
        )
        created.append(client)
        return client

    monkeypatch.setattr(tracing, "Langfuse", _build_fake_langfuse)
    monkeypatch.setenv("PROVISO_APP__ENV", "staging")
    monkeypatch.setenv("PROVISO_LANGFUSE__PUBLIC_KEY", "pk-lf-test-555555")
    monkeypatch.setenv("PROVISO_LANGFUSE__SECRET_KEY", "sk-lf-test-666666")
    settings = load_settings(_env_file=None)

    assert get_langfuse(settings) is not None
    assert len(created) == 1
    assert created[0].environment == "staging"
    assert created[0].release == __version__


def test_shutdown_tracing_is_safe_when_off_and_swallows_flush_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Safe no-op when tracing was never initialized.
    shutdown_tracing()

    dummy_pk = "pk-lf-test-333333"
    dummy_sk = "sk-lf-test-444444"
    fake_client = _FakeLangfuse(
        public_key=dummy_pk,
        secret_key=dummy_sk,
        base_url="https://cloud.langfuse.com",
        environment="local",
        release=__version__,
    )
    fake_client.fail_on_flush = True

    def _return_fake(
        *,
        public_key: str,
        secret_key: str,
        base_url: str,
        environment: str,
        release: str,
    ) -> _FakeLangfuse:
        del public_key, secret_key, base_url, environment, release
        return fake_client

    monkeypatch.setattr(tracing, "Langfuse", _return_fake)
    monkeypatch.setenv("PROVISO_LANGFUSE__PUBLIC_KEY", dummy_pk)
    monkeypatch.setenv("PROVISO_LANGFUSE__SECRET_KEY", dummy_sk)
    settings = load_settings(_env_file=None)

    assert get_langfuse(settings) is fake_client

    with structlog.testing.capture_logs() as captured:
        shutdown_tracing()

    assert len(captured) == 1
    assert captured[0]["event"] == "langfuse.shutdown_failed"
    assert captured[0]["log_level"] == "warning"
