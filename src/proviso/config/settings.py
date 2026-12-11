"""Application settings loaded from environment variables and .env files."""

import functools
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    SecretStr,
    TypeAdapter,
    ValidationError,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

from proviso.config.files import ModelsConfig, ProfileName, ProviderName
from proviso.errors import ConfigError

_HTTP_URL_ADAPTER: TypeAdapter[HttpUrl] = TypeAdapter(HttpUrl)
_DEFAULT_OPENROUTER_BASE_URL: HttpUrl = _HTTP_URL_ADAPTER.validate_python(
    "https://openrouter.ai/api/v1"
)
_DEFAULT_LANGFUSE_HOST: HttpUrl = _HTTP_URL_ADAPTER.validate_python("https://cloud.langfuse.com")
_PROVIDER_ORDER: tuple[ProviderName, ...] = ("openrouter", "google")
_PROVIDER_ENV_VARS: dict[ProviderName, str] = {
    "openrouter": "PROVISO_OPENROUTER__API_KEY",
    "google": "PROVISO_GOOGLE__API_KEY",
}


def _has_secret(value: SecretStr | None) -> bool:
    """Return True when a secret is set and contains non-whitespace characters."""
    return value is not None and bool(value.get_secret_value().strip())


class IngestDevice(StrEnum):
    """Hardware accelerator preference for Docling PDF parsing."""

    AUTO = "auto"
    CPU = "cpu"
    CUDA = "cuda"


class AppSettings(BaseModel):
    """Application runtime metadata and logging level."""

    model_config = ConfigDict(frozen=True)

    env: Literal["local", "dev", "staging", "prod"] = "local"
    name: str = "proviso"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


class LLMSettings(BaseModel):
    """LLM execution mode, active model profile, config path, and optional eval cache."""

    model_config = ConfigDict(frozen=True)

    mode: Literal["live", "stub"] = "live"
    profile: ProfileName = "dev"
    config_dir: Path = Path("config")
    cache: Literal["off", "sqlite"] = "off"
    cache_path: Path = Path(".cache/llm.sqlite")


class OpenRouterSettings(BaseModel):
    """OpenRouter gateway credentials, base URL, and optional attribution headers.

    ``app_url`` maps to ``HTTP-Referer`` and ``app_title`` maps to
    ``X-OpenRouter-Title`` (legacy ``X-Title`` is also accepted by OpenRouter).
    """

    model_config = ConfigDict(frozen=True)

    api_key: SecretStr | None = None
    base_url: HttpUrl = _DEFAULT_OPENROUTER_BASE_URL
    app_url: HttpUrl | None = None
    app_title: str | None = None


class GoogleSettings(BaseModel):
    """Google Gemini API key for the paid project (covered by AI Pro developer credits).

    Used for ``gemini-embedding-2`` embeddings in every profile and ``google:*``
    chat models in ``final``.
    """

    model_config = ConfigDict(frozen=True)

    api_key: SecretStr | None = None


class PineconeSettings(BaseModel):
    """Pinecone vector database credentials (used from M2)."""

    model_config = ConfigDict(frozen=True)

    api_key: SecretStr | None = None


class PostgresSettings(BaseModel):
    """PostgreSQL connection and async pool settings (used from M1).

    Keep per-task ``pool_size`` and ``max_overflow`` small so
    ``workers * (pool_size + max_overflow)`` stays bounded and pairs cleanly
    with AWS RDS Proxy at production scale (DESIGN §14).
    """

    model_config = ConfigDict(frozen=True)

    dsn: SecretStr | None = None
    pool_size: int = Field(default=5, ge=1, le=100)
    max_overflow: int = Field(default=5, ge=0, le=100)
    pool_timeout_s: float = Field(default=30.0, gt=0.0, le=300.0)
    echo: bool = False


class IngestSettings(BaseModel):
    """Policy corpus paths and Docling PDF parsing options (used from M1.2)."""

    model_config = ConfigDict(frozen=True)

    raw_dir: Path = Path("data/raw")
    cache_dir: Path = Path(".cache/docling")
    manifest_path: Path = Path("data/corpus/manifest.yaml")
    device: IngestDevice = IngestDevice.AUTO
    ocr: Literal["auto", "off", "force"] = "auto"
    table_mode: Literal["accurate", "fast"] = "accurate"
    num_threads: int = Field(default=4, ge=1, le=64)
    artifacts_path: Path | None = None


class RedisSettings(BaseModel):
    """Redis connection settings (used from M6)."""

    model_config = ConfigDict(frozen=True)

    url: SecretStr | None = None


class LangfuseSettings(BaseModel):
    """Langfuse tracing credentials and regional host (used from M0.3).

    Defaults to Langfuse Cloud EU (``https://cloud.langfuse.com``). For US
    projects set ``PROVISO_LANGFUSE__HOST=https://us.cloud.langfuse.com``.
    """

    model_config = ConfigDict(frozen=True)

    public_key: SecretStr | None = None
    secret_key: SecretStr | None = None
    host: HttpUrl = _DEFAULT_LANGFUSE_HOST


class AWSSettings(BaseModel):
    """AWS region settings (Mumbai ``ap-south-1`` by default)."""

    model_config = ConfigDict(frozen=True)

    region: str = "ap-south-1"


class Settings(BaseSettings):
    """Root application settings loaded from ``PROVISO_*`` environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="PROVISO_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    app: AppSettings = Field(default_factory=AppSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    openrouter: OpenRouterSettings = Field(default_factory=OpenRouterSettings)
    google: GoogleSettings = Field(default_factory=GoogleSettings)
    pinecone: PineconeSettings = Field(default_factory=PineconeSettings)
    postgres: PostgresSettings = Field(default_factory=PostgresSettings)
    ingest: IngestSettings = Field(default_factory=IngestSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    langfuse: LangfuseSettings = Field(default_factory=LangfuseSettings)
    aws: AWSSettings = Field(default_factory=AWSSettings)

    @model_validator(mode="after")
    def validate_cross_field_rules(self) -> Self:
        """Enforce pure environment-level cross-group invariants."""
        has_public = _has_secret(self.langfuse.public_key)
        has_secret = _has_secret(self.langfuse.secret_key)
        if has_public != has_secret:
            msg = (
                "Langfuse keys must be both set or both unset: provide both "
                "PROVISO_LANGFUSE__PUBLIC_KEY and PROVISO_LANGFUSE__SECRET_KEY, or neither."
            )
            raise ValueError(msg)

        return self


def validate_profile_credentials(settings: Settings, models_config: ModelsConfig) -> None:
    """Verify every provider referenced by the active profile has its API key set.

    Lives outside ``Settings`` because determining required providers needs the
    parsed ``config/models.yaml``, and ``Settings`` must not perform file I/O.
    ``PROVISO_GOOGLE__API_KEY`` is required in live mode for every profile because
    the shared ``embeddings`` block always uses ``provider: google``.
    """
    if settings.llm.mode == "stub":
        return

    profile = models_config.profile(settings.llm.profile)
    referenced_providers: set[ProviderName] = {ref.provider for _, ref in profile.all_model_refs()}
    referenced_providers.add(models_config.embeddings.provider)

    provider_secrets: dict[ProviderName, SecretStr | None] = {
        "openrouter": settings.openrouter.api_key,
        "google": settings.google.api_key,
    }
    missing = [
        _PROVIDER_ENV_VARS[provider]
        for provider in _PROVIDER_ORDER
        if provider in referenced_providers and not _has_secret(provider_secrets[provider])
    ]
    if missing:
        missing_vars = ", ".join(missing)
        msg = (
            f"Missing required environment variable(s) for profile {settings.llm.profile!r} "
            f"when PROVISO_LLM__MODE=live: {missing_vars}. "
            "Set them in your environment or .env file, or set PROVISO_LLM__MODE=stub "
            "to work offline."
        )
        raise ConfigError(msg)


def _format_validation_error(exc: ValidationError) -> str:
    """Format Pydantic validation errors into a readable multi-line message.

    Raw input values are intentionally omitted so secrets are never echoed.
    """
    lines = ["Invalid Proviso configuration:"]
    for error in exc.errors():
        loc = ".".join(str(part) for part in error["loc"])
        prefix = f"  - {loc}: " if loc else "  - "
        msg = error["msg"].removeprefix("Value error, ")
        lines.append(f"{prefix}{msg}")
    return "\n".join(lines)


def load_settings(**overrides: Any) -> Settings:
    """Load and validate application settings, wrapping failures in ConfigError."""
    try:
        return Settings(**overrides)
    except ValidationError as exc:
        raise ConfigError(_format_validation_error(exc)) from exc


@functools.lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached process-wide settings instance."""
    return load_settings()
