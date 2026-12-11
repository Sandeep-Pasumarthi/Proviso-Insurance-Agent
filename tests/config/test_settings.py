"""Unit tests for Proviso environment settings, secret masking, and profile credentials."""

from pathlib import Path

import pytest

from proviso.config import (
    IngestDevice,
    get_settings,
    load_models_config,
    load_settings,
    validate_profile_credentials,
)
from proviso.errors import ConfigError

REPO_CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


def test_defaults_load_in_stub_mode() -> None:
    settings = load_settings(_env_file=None)

    assert settings.app.env == "local"
    assert settings.app.name == "proviso"
    assert settings.app.log_level == "INFO"
    assert settings.llm.mode == "stub"
    assert settings.llm.profile == "dev"
    assert settings.llm.config_dir == Path("config")
    assert settings.llm.cache == "off"
    assert settings.llm.cache_path == Path(".cache/llm.sqlite")
    assert settings.openrouter.api_key is None
    assert str(settings.openrouter.base_url) == "https://openrouter.ai/api/v1"
    assert settings.openrouter.app_url is None
    assert settings.openrouter.app_title is None
    assert settings.google.api_key is None
    assert settings.pinecone.api_key is None
    assert settings.postgres.dsn is None
    assert settings.postgres.pool_size == 5
    assert settings.postgres.max_overflow == 5
    assert settings.postgres.pool_timeout_s == 30.0
    assert settings.postgres.echo is False
    assert settings.ingest.raw_dir == Path("data/raw")
    assert settings.ingest.cache_dir == Path(".cache/docling")
    assert settings.ingest.manifest_path == Path("data/corpus/manifest.yaml")
    assert settings.ingest.device == IngestDevice.AUTO
    assert settings.ingest.ocr == "auto"
    assert settings.ingest.table_mode == "accurate"
    assert settings.ingest.num_threads == 4
    assert settings.ingest.artifacts_path is None
    assert settings.redis.url is None
    assert settings.langfuse.public_key is None
    assert settings.langfuse.secret_key is None
    assert str(settings.langfuse.host) == "https://cloud.langfuse.com/"
    assert settings.aws.region == "ap-south-1"


def test_ingest_settings_overrides_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROVISO_INGEST__RAW_DIR", "custom/raw")
    monkeypatch.setenv("PROVISO_INGEST__CACHE_DIR", "custom/cache")
    monkeypatch.setenv("PROVISO_INGEST__MANIFEST_PATH", "custom/manifest.yaml")
    monkeypatch.setenv("PROVISO_INGEST__DEVICE", "cuda")
    monkeypatch.setenv("PROVISO_INGEST__OCR", "off")
    monkeypatch.setenv("PROVISO_INGEST__TABLE_MODE", "fast")
    monkeypatch.setenv("PROVISO_INGEST__NUM_THREADS", "8")
    monkeypatch.setenv("PROVISO_INGEST__ARTIFACTS_PATH", "models/docling")

    settings = load_settings(_env_file=None)
    assert settings.ingest.raw_dir == Path("custom/raw")
    assert settings.ingest.cache_dir == Path("custom/cache")
    assert settings.ingest.manifest_path == Path("custom/manifest.yaml")
    assert settings.ingest.device == IngestDevice.CUDA
    assert settings.ingest.ocr == "off"
    assert settings.ingest.table_mode == "fast"
    assert settings.ingest.num_threads == 8
    assert settings.ingest.artifacts_path == Path("models/docling")


@pytest.mark.parametrize(
    ("env_var", "bad_value"),
    [
        ("PROVISO_INGEST__DEVICE", "tpu"),
        ("PROVISO_INGEST__OCR", "always"),
        ("PROVISO_INGEST__TABLE_MODE", "ultra"),
        ("PROVISO_INGEST__NUM_THREADS", "0"),
        ("PROVISO_INGEST__NUM_THREADS", "65"),
    ],
)
def test_ingest_settings_reject_invalid_values(
    monkeypatch: pytest.MonkeyPatch,
    env_var: str,
    bad_value: str,
) -> None:
    monkeypatch.setenv(env_var, bad_value)

    with pytest.raises(ConfigError):
        load_settings(_env_file=None)


def test_postgres_pool_settings_overrides_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PROVISO_POSTGRES__POOL_SIZE", "8")
    monkeypatch.setenv("PROVISO_POSTGRES__MAX_OVERFLOW", "2")
    monkeypatch.setenv("PROVISO_POSTGRES__POOL_TIMEOUT_S", "15.5")
    monkeypatch.setenv("PROVISO_POSTGRES__ECHO", "true")

    settings = load_settings(_env_file=None)
    assert settings.postgres.pool_size == 8
    assert settings.postgres.max_overflow == 2
    assert settings.postgres.pool_timeout_s == 15.5
    assert settings.postgres.echo is True


@pytest.mark.parametrize(
    ("env_var", "bad_value"),
    [
        ("PROVISO_POSTGRES__POOL_SIZE", "0"),
        ("PROVISO_POSTGRES__POOL_SIZE", "101"),
        ("PROVISO_POSTGRES__MAX_OVERFLOW", "-1"),
        ("PROVISO_POSTGRES__POOL_TIMEOUT_S", "0"),
        ("PROVISO_POSTGRES__POOL_TIMEOUT_S", "-5"),
    ],
)
def test_postgres_pool_settings_reject_invalid_bounds(
    monkeypatch: pytest.MonkeyPatch,
    env_var: str,
    bad_value: str,
) -> None:
    monkeypatch.setenv(env_var, bad_value)

    with pytest.raises(ConfigError):
        load_settings(_env_file=None)


def test_llm_cache_settings_defaults_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    default_settings = load_settings(_env_file=None)
    assert default_settings.llm.cache == "off"
    assert default_settings.llm.cache_path == Path(".cache/llm.sqlite")

    monkeypatch.setenv("PROVISO_LLM__CACHE", "sqlite")
    monkeypatch.setenv("PROVISO_LLM__CACHE_PATH", ".cache/eval-e2.sqlite")
    overridden = load_settings(_env_file=None)
    assert overridden.llm.cache == "sqlite"
    assert overridden.llm.cache_path == Path(".cache/eval-e2.sqlite")

    monkeypatch.setenv("PROVISO_LLM__CACHE", "redis")
    with pytest.raises(ConfigError):
        load_settings(_env_file=None)


def test_env_overrides_nested_delimiter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROVISO_APP__ENV", "staging")
    monkeypatch.setenv("PROVISO_APP__NAME", "proviso-staging")
    monkeypatch.setenv("PROVISO_APP__LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("PROVISO_LLM__PROFILE", "final")
    monkeypatch.setenv("PROVISO_LLM__CONFIG_DIR", "custom-config")
    monkeypatch.setenv("PROVISO_OPENROUTER__APP_URL", "https://proviso.example.com")
    monkeypatch.setenv("PROVISO_OPENROUTER__APP_TITLE", "Proviso Claims")
    monkeypatch.setenv("PROVISO_LANGFUSE__HOST", "https://us.cloud.langfuse.com")
    monkeypatch.setenv("PROVISO_AWS__REGION", "us-east-1")

    settings = load_settings(_env_file=None)

    assert settings.app.env == "staging"
    assert settings.app.name == "proviso-staging"
    assert settings.app.log_level == "DEBUG"
    assert settings.llm.profile == "final"
    assert settings.llm.config_dir == Path("custom-config")
    assert str(settings.openrouter.app_url) == "https://proviso.example.com/"
    assert settings.openrouter.app_title == "Proviso Claims"
    assert str(settings.langfuse.host) == "https://us.cloud.langfuse.com/"
    assert settings.aws.region == "us-east-1"


def test_secrets_are_masked_in_repr_str_and_json(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_or_value = "or-test-value-98765"
    fake_google_value = "gpaid-test-value-98765"
    fake_pg_value = "postgresql+psycopg://proviso:pgval98765@localhost:5432/proviso"
    fake_redis_value = "redis://:rval98765@localhost:6379/0"
    fake_lf_pub = "pk-lf-test-98765"
    fake_lf_priv = "sk-lf-test-98765"

    monkeypatch.setenv("PROVISO_OPENROUTER__API_KEY", fake_or_value)
    monkeypatch.setenv("PROVISO_GOOGLE__API_KEY", fake_google_value)
    monkeypatch.setenv("PROVISO_POSTGRES__DSN", fake_pg_value)
    monkeypatch.setenv("PROVISO_REDIS__URL", fake_redis_value)
    monkeypatch.setenv("PROVISO_LANGFUSE__PUBLIC_KEY", fake_lf_pub)
    monkeypatch.setenv("PROVISO_LANGFUSE__SECRET_KEY", fake_lf_priv)

    settings = load_settings(_env_file=None)
    rendered = [repr(settings), str(settings), settings.model_dump_json()]

    sensitive_values = (
        fake_or_value,
        fake_google_value,
        fake_pg_value,
        fake_redis_value,
        fake_lf_pub,
        fake_lf_priv,
    )
    for sensitive in sensitive_values:
        for output in rendered:
            assert sensitive not in output

    assert "**********" in settings.model_dump_json()
    assert settings.openrouter.api_key is not None
    assert settings.openrouter.api_key.get_secret_value() == fake_or_value
    assert settings.google.api_key is not None
    assert settings.google.api_key.get_secret_value() == fake_google_value


@pytest.mark.parametrize(
    ("env_var", "value"),
    [
        ("PROVISO_LANGFUSE__PUBLIC_KEY", "pk-lf-only-one"),
        ("PROVISO_LANGFUSE__SECRET_KEY", "sk-lf-only-one"),
    ],
)
def test_partial_langfuse_keys_fail(
    monkeypatch: pytest.MonkeyPatch,
    env_var: str,
    value: str,
) -> None:
    monkeypatch.setenv(env_var, value)

    with pytest.raises(ConfigError) as exc_info:
        load_settings(_env_file=None)

    assert "PROVISO_LANGFUSE__PUBLIC_KEY" in str(exc_info.value)
    assert "PROVISO_LANGFUSE__SECRET_KEY" in str(exc_info.value)


def test_get_settings_is_cached_and_clearable(monkeypatch: pytest.MonkeyPatch) -> None:
    first = get_settings()
    second = get_settings()
    assert first is second

    monkeypatch.setenv("PROVISO_APP__ENV", "dev")
    assert get_settings() is first

    get_settings.cache_clear()
    refreshed = get_settings()
    assert refreshed is not first
    assert refreshed.app.env == "dev"


def test_validate_profile_credentials_dev_missing_google_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PROVISO_LLM__MODE", "live")
    monkeypatch.setenv("PROVISO_LLM__PROFILE", "dev")
    monkeypatch.setenv("PROVISO_OPENROUTER__API_KEY", "or-live-test-value-11111")

    settings = load_settings(_env_file=None)
    models = load_models_config(REPO_CONFIG_DIR)

    with pytest.raises(ConfigError) as exc_info:
        validate_profile_credentials(settings, models)

    message = str(exc_info.value)
    assert "PROVISO_GOOGLE__API_KEY" in message
    assert "PROVISO_LLM__MODE=stub" in message


def test_validate_profile_credentials_dev_missing_openrouter_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PROVISO_LLM__MODE", "live")
    monkeypatch.setenv("PROVISO_LLM__PROFILE", "dev")
    monkeypatch.setenv("PROVISO_GOOGLE__API_KEY", "gpaid-live-test-value-11111")

    settings = load_settings(_env_file=None)
    models = load_models_config(REPO_CONFIG_DIR)

    with pytest.raises(ConfigError) as exc_info:
        validate_profile_credentials(settings, models)

    message = str(exc_info.value)
    assert "PROVISO_OPENROUTER__API_KEY" in message
    assert "PROVISO_LLM__MODE=stub" in message


@pytest.mark.parametrize("profile_name", ["dev", "final"])
def test_validate_profile_credentials_passes_with_all_keys(
    monkeypatch: pytest.MonkeyPatch,
    profile_name: str,
) -> None:
    monkeypatch.setenv("PROVISO_LLM__MODE", "live")
    monkeypatch.setenv("PROVISO_LLM__PROFILE", profile_name)
    monkeypatch.setenv("PROVISO_OPENROUTER__API_KEY", "or-live-test-value-11111")
    monkeypatch.setenv("PROVISO_GOOGLE__API_KEY", "gpaid-live-test-value-11111")

    settings = load_settings(_env_file=None)
    models = load_models_config(REPO_CONFIG_DIR)

    validate_profile_credentials(settings, models)


@pytest.mark.parametrize("profile_name", ["dev", "final"])
def test_validate_profile_credentials_stub_mode_never_requires_keys(
    monkeypatch: pytest.MonkeyPatch,
    profile_name: str,
) -> None:
    monkeypatch.setenv("PROVISO_LLM__MODE", "stub")
    monkeypatch.setenv("PROVISO_LLM__PROFILE", profile_name)

    settings = load_settings(_env_file=None)
    models = load_models_config(REPO_CONFIG_DIR)

    validate_profile_credentials(settings, models)
