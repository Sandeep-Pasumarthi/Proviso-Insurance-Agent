"""Typed Pydantic schemas and safe YAML loaders for Proviso config files."""

from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    ValidationError,
    field_validator,
    model_validator,
)

from proviso.errors import ConfigError

ProviderName = Literal["openrouter", "google"]
ProfileName = Literal["dev", "final"]
_VALID_PROVIDERS: frozenset[str] = frozenset({"openrouter", "google"})


class ModelRef(BaseModel):
    """Parsed ``provider:model`` reference with derived model family."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: ProviderName
    model: str = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _coerce_from_string(cls, data: object) -> object:
        if isinstance(data, str):
            provider, sep, model = data.partition(":")
            if not sep or provider not in _VALID_PROVIDERS or not model:
                msg = (
                    f"Model reference {data!r} must use 'provider:model' format where provider is "
                    "'openrouter' or 'google' (for example, "
                    "'openrouter:deepseek/deepseek-v4.1-flash' or 'google:gemini-4-hydrogen')."
                )
                raise ValueError(msg)
            return {"provider": provider, "model": model}
        return data

    @model_validator(mode="after")
    def _validate_model_format(self) -> Self:
        if any(ch.isspace() for ch in self.model):
            msg = f"Model name {self.model!r} must not contain whitespace."
            raise ValueError(msg)
        if self.provider == "openrouter":
            family, slash, remainder = self.model.partition("/")
            if not slash or not family or not remainder:
                msg = (
                    f"OpenRouter model reference '{self}' must include 'family/model' "
                    "(for example, 'openrouter:deepseek/deepseek-v4.1-flash')."
                )
                raise ValueError(msg)
        elif "/" in self.model:
            msg = (
                f"Google model reference '{self}' must not include a '/' prefix "
                "(for example, 'google:gemini-4-hydrogen')."
            )
            raise ValueError(msg)
        return self

    @classmethod
    def parse(cls, raw: str) -> Self:
        """Parse a ``provider:model`` string into a validated ``ModelRef``."""
        return cls.model_validate(raw)

    @property
    def family(self) -> str:
        """Return the normalized model family (for example, 'deepseek', 'z-ai', 'google')."""
        if self.provider == "google":
            return "google"
        return self.model.partition("/")[0].lower()

    def __str__(self) -> str:
        return f"{self.provider}:{self.model}"


class RoleModel(BaseModel):
    """Model routing configuration for a single agent role."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    primary: ModelRef
    fallbacks: tuple[ModelRef, ...] = ()
    temperature: float = Field(ge=0.0, le=2.0)
    max_tokens: PositiveInt


class RolesConfig(BaseModel):
    """Required model configurations for every agent role in Proviso."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    intake: RoleModel
    supervisor: RoleModel
    medical_reviewer: RoleModel
    coverage_analyst: RoleModel
    exclusion_advocate: RoleModel
    adjudicator: RoleModel
    verifier: RoleModel
    followup_chat: RoleModel


class Profile(BaseModel):
    """Complete model lineup (all 8 agent roles plus reranker) for one profile."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    roles: RolesConfig
    reranker: ModelRef

    @model_validator(mode="after")
    def validate_verifier_independence(self) -> Self:
        """Enforce DESIGN §6.4/§6.5: verifier primary and fallbacks must differ from adjudicator."""
        adjudicator_family = self.roles.adjudicator.primary.family
        verifier_candidates: list[tuple[str, ModelRef]] = [
            ("roles.verifier.primary", self.roles.verifier.primary),
            *(
                (f"roles.verifier.fallbacks[{idx}]", fallback)
                for idx, fallback in enumerate(self.roles.verifier.fallbacks)
            ),
        ]
        for field_path, ref in verifier_candidates:
            if ref.family == adjudicator_family:
                msg = (
                    f"{field_path} ({ref}) must come from a different model family than "
                    f"adjudicator ({self.roles.adjudicator.primary}; both are in family "
                    f"{ref.family!r}). Update {field_path} in models.yaml."
                )
                raise ValueError(msg)
        return self

    def role_items(self) -> tuple[tuple[str, RoleModel], ...]:
        """Return all configured ``(role_name, RoleModel)`` pairs in declaration order."""
        return (
            ("intake", self.roles.intake),
            ("supervisor", self.roles.supervisor),
            ("medical_reviewer", self.roles.medical_reviewer),
            ("coverage_analyst", self.roles.coverage_analyst),
            ("exclusion_advocate", self.roles.exclusion_advocate),
            ("adjudicator", self.roles.adjudicator),
            ("verifier", self.roles.verifier),
            ("followup_chat", self.roles.followup_chat),
        )

    def all_model_refs(self) -> tuple[tuple[str, ModelRef], ...]:
        """Return every ``(field_path, ModelRef)`` referenced by this profile."""
        refs: list[tuple[str, ModelRef]] = []
        for role_name, role_cfg in self.role_items():
            refs.append((f"roles.{role_name}.primary", role_cfg.primary))
            for idx, fallback in enumerate(role_cfg.fallbacks):
                refs.append((f"roles.{role_name}.fallbacks[{idx}]", fallback))
        refs.append(("reranker", self.reranker))
        return tuple(refs)


class EmbeddingsConfig(BaseModel):
    """Dense embedding model shared across all profiles (DESIGN §6.5)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: Literal["google"]
    model: str = Field(min_length=1)
    output_dimensionality: PositiveInt

    @field_validator("model")
    @classmethod
    def validate_embedding_model_name(cls, value: str) -> str:
        if any(ch.isspace() for ch in value) or "/" in value or ":" in value:
            msg = (
                f"Embedding model {value!r} must be a bare Gemini model name without "
                "a provider prefix, '/', or whitespace (for example, 'gemini-embedding-2')."
            )
            raise ValueError(msg)
        return value


class GoogleModelPrice(BaseModel):
    """Standard paid-tier USD per million tokens for a Google Gemini model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    input: float = Field(ge=0.0)
    output: float = Field(ge=0.0)


class ModelsConfig(BaseModel):
    """Root schema for ``config/models.yaml``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    default_profile: str = Field(min_length=1)
    profiles: dict[str, Profile] = Field(min_length=1)
    embeddings: EmbeddingsConfig
    google_pricing_usd_per_million: dict[str, GoogleModelPrice]

    @model_validator(mode="after")
    def validate_config_invariants(self) -> Self:
        """Enforce cross-profile invariants from DESIGN §6.5."""
        if self.default_profile not in self.profiles:
            available = ", ".join(sorted(self.profiles))
            msg = (
                f"default_profile {self.default_profile!r} is not defined in profiles "
                f"(available: {available})."
            )
            raise ValueError(msg)

        priced_models = set(self.google_pricing_usd_per_million)
        required_google_models: dict[str, str] = {
            self.embeddings.model: "embeddings.model",
        }
        for profile_name, profile in self.profiles.items():
            for field_path, ref in profile.all_model_refs():
                if ref.provider == "google":
                    required_google_models.setdefault(
                        ref.model, f"profiles.{profile_name}.{field_path}"
                    )

        missing_prices = sorted(
            (model_name, source_path)
            for model_name, source_path in required_google_models.items()
            if model_name not in priced_models
        )
        if missing_prices:
            details = ", ".join(f"{model!r} (from {path})" for model, path in missing_prices)
            msg = (
                "Missing google_pricing_usd_per_million entry for paid Google model(s): "
                f"{details}. Add input/output USD per million tokens from "
                "https://ai.google.dev/gemini-api/docs/pricing."
            )
            raise ValueError(msg)

        return self

    def profile(self, name: str) -> Profile:
        """Return the named ``Profile`` or raise ``ConfigError`` if unknown."""
        if name not in self.profiles:
            available = ", ".join(sorted(self.profiles))
            msg = f"Unknown model profile {name!r} (available: {available})."
            raise ConfigError(msg)
        return self.profiles[name]


class ProfileCostLimits(BaseModel):
    """Per-profile maximum USD spend per claim (DESIGN §6.5, §6.6)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dev: float = Field(gt=0.0)
    final: float = Field(gt=0.0)

    def for_profile(self, profile_name: ProfileName) -> float:
        """Return the per-claim USD budget cap for ``profile_name``."""
        return self.dev if profile_name == "dev" else self.final


class LimitsConfig(BaseModel):
    """Hard run limits enforced in code (DESIGN §6.6)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    recursion_limit: PositiveInt
    supervisor_max_decisions: PositiveInt
    specialist_max_model_calls: PositiveInt
    specialist_max_tool_calls: PositiveInt
    max_retrievals_per_run: PositiveInt
    repeat_action_threshold: PositiveInt
    verifier_max_retries: PositiveInt
    max_handler_interrupts: PositiveInt
    run_segment_timeout_s: PositiveInt
    llm_call_timeout_s: PositiveInt
    llm_max_retries: PositiveInt
    max_cost_usd_per_claim: ProfileCostLimits
    max_tokens_per_claim: PositiveInt


def _load_yaml_model[T: BaseModel](path: Path, model_cls: type[T]) -> T:
    """Safely load a YAML file and validate it against ``model_cls``."""
    if not path.is_file():
        raise ConfigError(f"Configuration file not found: {path}")

    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"Failed to read configuration file {path}: {exc}") from exc

    try:
        raw_data: object = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Failed to parse YAML in {path}: {exc}") from exc

    if raw_data is None:
        raise ConfigError(f"Configuration file is empty: {path}")

    try:
        return model_cls.model_validate(raw_data)
    except ValidationError as exc:
        lines = [f"Invalid configuration in {path}:"]
        for error in exc.errors():
            loc = ".".join(str(part) for part in error["loc"])
            prefix = f"  - {loc}: " if loc else "  - "
            msg = error["msg"].removeprefix("Value error, ")
            lines.append(f"{prefix}{msg}")
        raise ConfigError("\n".join(lines)) from exc


def load_models_config(config_dir: Path) -> ModelsConfig:
    """Load and validate ``models.yaml`` from ``config_dir``."""
    return _load_yaml_model(config_dir / "models.yaml", ModelsConfig)


def load_limits_config(config_dir: Path) -> LimitsConfig:
    """Load and validate ``limits.yaml`` from ``config_dir``."""
    return _load_yaml_model(config_dir / "limits.yaml", LimitsConfig)
