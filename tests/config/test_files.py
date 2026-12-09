"""Unit tests for config/models.yaml and config/limits.yaml loaders."""

import json
from pathlib import Path
from typing import Any

import pytest

from proviso.config import ModelRef, load_limits_config, load_models_config
from proviso.errors import ConfigError

REPO_CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


def _write_yaml(path: Path, payload: dict[str, Any]) -> None:
    # JSON is valid YAML 1.2, so yaml.safe_load reads it cleanly without
    # triggering reportUnknownMemberType on types-pyyaml's yaml.safe_dump stub.
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _valid_limits_payload() -> dict[str, Any]:
    return {
        "recursion_limit": 60,
        "supervisor_max_decisions": 15,
        "specialist_max_model_calls": 8,
        "specialist_max_tool_calls": 6,
        "max_retrievals_per_run": 25,
        "repeat_action_threshold": 2,
        "verifier_max_retries": 2,
        "max_handler_interrupts": 3,
        "run_segment_timeout_s": 240,
        "llm_call_timeout_s": 60,
        "llm_max_retries": 3,
        "max_cost_usd_per_claim": {"dev": 0.05, "final": 0.50},
        "max_tokens_per_claim": 400000,
    }


def _role(
    primary: str,
    fallbacks: list[str],
    *,
    temperature: float = 0.0,
    max_tokens: int = 4096,
) -> dict[str, Any]:
    return {
        "primary": primary,
        "fallbacks": list(fallbacks),
        "temperature": temperature,
        "max_tokens": max_tokens,
    }


def _valid_models_payload() -> dict[str, Any]:
    dev_strong_primary = "openrouter:deepseek/deepseek-v4.1-flash"
    dev_strong_fb = ["openrouter:z-ai/glm-5.3-flash"]
    dev_fast_primary = "openrouter:z-ai/glm-5.3-flash"
    dev_fast_fb = ["openrouter:deepseek/deepseek-v4.1-flash"]

    final_strong_primary = "openrouter:anthropic/claude-sonnet-5.5"
    final_strong_fb = ["openrouter:openai/gpt-6.2-sol"]
    final_fast_primary = "openrouter:anthropic/claude-haiku-5.5"
    final_fast_fb = ["google:gemini-4-hydrogen"]

    return {
        "default_profile": "dev",
        "profiles": {
            "dev": {
                "roles": {
                    "intake": _role(dev_fast_primary, dev_fast_fb, max_tokens=2048),
                    "supervisor": _role(dev_strong_primary, dev_strong_fb),
                    "medical_reviewer": _role(dev_strong_primary, dev_strong_fb),
                    "coverage_analyst": _role(dev_strong_primary, dev_strong_fb),
                    "exclusion_advocate": _role(dev_strong_primary, dev_strong_fb),
                    "adjudicator": _role(dev_strong_primary, dev_strong_fb),
                    "verifier": _role(
                        "openrouter:z-ai/glm-5.3-flash",
                        ["openrouter:z-ai/glm-5.3-flashx"],
                        max_tokens=2048,
                    ),
                    "followup_chat": _role(
                        dev_fast_primary,
                        dev_fast_fb,
                        temperature=0.1,
                        max_tokens=2048,
                    ),
                },
                "reranker": "openrouter:cohere/rerank-5-fast",
            },
            "final": {
                "roles": {
                    "intake": _role(final_fast_primary, final_fast_fb, max_tokens=2048),
                    "supervisor": _role(final_strong_primary, final_strong_fb),
                    "medical_reviewer": _role(final_strong_primary, final_strong_fb),
                    "coverage_analyst": _role(final_strong_primary, final_strong_fb),
                    "exclusion_advocate": _role(final_strong_primary, final_strong_fb),
                    "adjudicator": _role(final_strong_primary, final_strong_fb),
                    "verifier": _role(
                        "google:gemini-4-hydrogen",
                        ["openrouter:openai/gpt-6.2-sol"],
                        max_tokens=2048,
                    ),
                    "followup_chat": _role(
                        final_fast_primary,
                        final_fast_fb,
                        temperature=0.1,
                        max_tokens=2048,
                    ),
                },
                "reranker": "openrouter:cohere/rerank-5-fast",
            },
        },
        "embeddings": {
            "provider": "google",
            "model": "gemini-embedding-2",
            "output_dimensionality": 768,
        },
        "google_pricing_usd_per_million": {
            "gemini-4-hydrogen": {"input": 1.50, "output": 7.50},
            "gemini-embedding-2": {"input": 0.20, "output": 0.0},
        },
    }


def test_real_models_yaml_validates() -> None:
    models = load_models_config(REPO_CONFIG_DIR)

    assert models.default_profile == "dev"
    dev = models.profile("dev")
    final = models.profile("final")

    expected_roles = [
        "intake",
        "supervisor",
        "medical_reviewer",
        "coverage_analyst",
        "exclusion_advocate",
        "adjudicator",
        "verifier",
        "followup_chat",
    ]
    for profile in (dev, final):
        assert [name for name, _ in profile.role_items()] == expected_roles
        adjudicator_family = profile.roles.adjudicator.primary.family
        verifier_families = [
            ref.family
            for ref in (profile.roles.verifier.primary, *profile.roles.verifier.fallbacks)
        ]
        assert adjudicator_family not in verifier_families

    assert str(dev.roles.adjudicator.primary) == "openrouter:deepseek/deepseek-v4.1-flash"
    assert str(dev.roles.verifier.primary) == "openrouter:z-ai/glm-5.3-flash"
    assert [str(ref) for ref in dev.roles.verifier.fallbacks] == ["openrouter:z-ai/glm-5.3-flashx"]
    assert str(dev.reranker) == "openrouter:cohere/rerank-5-fast"
    assert str(final.reranker) == "openrouter:cohere/rerank-5-fast"
    assert models.embeddings.provider == "google"
    assert models.embeddings.model == "gemini-embedding-2"
    assert models.embeddings.output_dimensionality == 1024
    assert "gemini-4-hydrogen" in models.google_pricing_usd_per_million
    assert "gemini-embedding-2" in models.google_pricing_usd_per_million


def test_model_ref_parses_provider_model_and_family() -> None:
    or_deepseek = ModelRef.parse("openrouter:deepseek/deepseek-v4.1-flash")
    assert or_deepseek.provider == "openrouter"
    assert or_deepseek.model == "deepseek/deepseek-v4.1-flash"
    assert or_deepseek.family == "deepseek"

    or_zai = ModelRef.parse("openrouter:z-ai/glm-5.3-flash")
    assert or_zai.provider == "openrouter"
    assert or_zai.model == "z-ai/glm-5.3-flash"
    assert or_zai.family == "z-ai"

    or_reranker = ModelRef.parse("openrouter:cohere/rerank-5-fast")
    assert or_reranker.provider == "openrouter"
    assert or_reranker.model == "cohere/rerank-5-fast"
    assert or_reranker.family == "cohere"

    google_ref = ModelRef.parse("google:gemini-4-hydrogen")
    assert google_ref.provider == "google"
    assert google_ref.model == "gemini-4-hydrogen"
    assert google_ref.family == "google"


def test_real_limits_yaml_matches_design_defaults() -> None:
    limits = load_limits_config(REPO_CONFIG_DIR)

    assert limits.recursion_limit == 60
    assert limits.supervisor_max_decisions == 15
    assert limits.specialist_max_model_calls == 8
    assert limits.specialist_max_tool_calls == 6
    assert limits.max_retrievals_per_run == 25
    assert limits.repeat_action_threshold == 2
    assert limits.verifier_max_retries == 2
    assert limits.max_handler_interrupts == 3
    assert limits.run_segment_timeout_s == 240
    assert limits.llm_call_timeout_s == 60
    assert limits.llm_max_retries == 3
    assert limits.max_cost_usd_per_claim.dev == 0.05
    assert limits.max_cost_usd_per_claim.final == 0.50
    assert limits.max_cost_usd_per_claim.for_profile("dev") == 0.05
    assert limits.max_cost_usd_per_claim.for_profile("final") == 0.50
    assert limits.max_tokens_per_claim == 400000


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("recursion_limit", 0),
        ("recursion_limit", -5),
    ],
)
def test_non_positive_limit_is_rejected(
    tmp_path: Path,
    field_name: str,
    bad_value: int,
) -> None:
    payload = _valid_limits_payload()
    payload[field_name] = bad_value
    _write_yaml(tmp_path / "limits.yaml", payload)

    with pytest.raises(ConfigError) as exc_info:
        load_limits_config(tmp_path)

    assert field_name in str(exc_info.value)


@pytest.mark.parametrize(
    ("profile_name", "bad_value"),
    [
        ("dev", 0.0),
        ("dev", -0.05),
        ("final", 0.0),
        ("final", -0.25),
    ],
)
def test_non_positive_cost_cap_is_rejected(
    tmp_path: Path,
    profile_name: str,
    bad_value: float,
) -> None:
    payload = _valid_limits_payload()
    payload["max_cost_usd_per_claim"][profile_name] = bad_value
    _write_yaml(tmp_path / "limits.yaml", payload)

    with pytest.raises(ConfigError) as exc_info:
        load_limits_config(tmp_path)

    message = str(exc_info.value)
    assert "max_cost_usd_per_claim" in message
    assert profile_name in message


@pytest.mark.parametrize("missing_profile", ["dev", "final"])
def test_missing_cost_cap_profile_is_rejected(tmp_path: Path, missing_profile: str) -> None:
    payload = _valid_limits_payload()
    del payload["max_cost_usd_per_claim"][missing_profile]
    _write_yaml(tmp_path / "limits.yaml", payload)

    with pytest.raises(ConfigError) as exc_info:
        load_limits_config(tmp_path)

    message = str(exc_info.value)
    assert "max_cost_usd_per_claim" in message
    assert missing_profile in message


def test_unknown_cost_cap_profile_is_rejected(tmp_path: Path) -> None:
    payload = _valid_limits_payload()
    payload["max_cost_usd_per_claim"]["staging"] = 0.25
    _write_yaml(tmp_path / "limits.yaml", payload)

    with pytest.raises(ConfigError) as exc_info:
        load_limits_config(tmp_path)

    assert "staging" in str(exc_info.value)


def test_unknown_key_in_limits_is_rejected(tmp_path: Path) -> None:
    payload = _valid_limits_payload()
    payload["unexpected_limit"] = 42
    _write_yaml(tmp_path / "limits.yaml", payload)

    with pytest.raises(ConfigError) as exc_info:
        load_limits_config(tmp_path)

    assert "unexpected_limit" in str(exc_info.value)


def test_unknown_key_in_models_is_rejected(tmp_path: Path) -> None:
    payload = _valid_models_payload()
    payload["unknown_section"] = {"enabled": True}
    _write_yaml(tmp_path / "models.yaml", payload)

    with pytest.raises(ConfigError) as exc_info:
        load_models_config(tmp_path)

    assert "unknown_section" in str(exc_info.value)


def test_missing_role_in_one_profile_is_rejected(tmp_path: Path) -> None:
    payload = _valid_models_payload()
    del payload["profiles"]["final"]["roles"]["exclusion_advocate"]
    _write_yaml(tmp_path / "models.yaml", payload)

    with pytest.raises(ConfigError) as exc_info:
        load_models_config(tmp_path)

    assert "exclusion_advocate" in str(exc_info.value)


def test_verifier_same_family_as_adjudicator_is_rejected(tmp_path: Path) -> None:
    payload = _valid_models_payload()
    payload["profiles"]["dev"]["roles"]["verifier"]["primary"] = (
        "openrouter:deepseek/deepseek-v4.1-flash"
    )
    _write_yaml(tmp_path / "models.yaml", payload)

    with pytest.raises(ConfigError) as exc_info:
        load_models_config(tmp_path)

    message = str(exc_info.value)
    assert "different model family" in message
    assert "Value error, " not in message


def test_verifier_fallback_same_family_as_adjudicator_is_rejected(tmp_path: Path) -> None:
    payload = _valid_models_payload()
    payload["profiles"]["final"]["roles"]["verifier"]["fallbacks"] = [
        "openrouter:openai/gpt-6.2-sol",
        "openrouter:anthropic/claude-haiku-5.5",
    ]
    _write_yaml(tmp_path / "models.yaml", payload)

    with pytest.raises(ConfigError) as exc_info:
        load_models_config(tmp_path)

    message = str(exc_info.value)
    assert "different model family" in message
    assert "roles.verifier.fallbacks[1]" in message
    assert "Value error, " not in message


@pytest.mark.parametrize("missing_model", ["gemini-4-hydrogen", "gemini-embedding-2"])
def test_google_model_missing_from_price_table_is_rejected(
    tmp_path: Path,
    missing_model: str,
) -> None:
    payload = _valid_models_payload()
    del payload["google_pricing_usd_per_million"][missing_model]
    _write_yaml(tmp_path / "models.yaml", payload)

    with pytest.raises(ConfigError) as exc_info:
        load_models_config(tmp_path)

    message = str(exc_info.value)
    assert "google_pricing_usd_per_million" in message
    assert missing_model in message


@pytest.mark.parametrize(
    "bad_ref",
    [
        "anthropic/claude-sonnet-5.5",
        "bedrock:anthropic/claude-sonnet-5.5",
        "openrouter:no-slash-model",
        "google:google/gemini-4-hydrogen",
        "google:",
    ],
)
def test_invalid_model_ref_is_rejected(tmp_path: Path, bad_ref: str) -> None:
    payload = _valid_models_payload()
    payload["profiles"]["final"]["roles"]["intake"]["primary"] = bad_ref
    _write_yaml(tmp_path / "models.yaml", payload)

    with pytest.raises(ConfigError):
        load_models_config(tmp_path)


def test_default_profile_unknown_is_rejected(tmp_path: Path) -> None:
    payload = _valid_models_payload()
    payload["default_profile"] = "staging"
    _write_yaml(tmp_path / "models.yaml", payload)

    with pytest.raises(ConfigError) as exc_info:
        load_models_config(tmp_path)

    message = str(exc_info.value)
    assert "default_profile" in message
    assert "staging" in message


def test_embeddings_wrong_provider_is_rejected(tmp_path: Path) -> None:
    payload = _valid_models_payload()
    payload["embeddings"]["provider"] = "openrouter"
    _write_yaml(tmp_path / "models.yaml", payload)

    with pytest.raises(ConfigError) as exc_info:
        load_models_config(tmp_path)

    assert "provider" in str(exc_info.value)


def test_unknown_profile_lookup_raises_config_error() -> None:
    models = load_models_config(REPO_CONFIG_DIR)

    with pytest.raises(ConfigError) as exc_info:
        models.profile("does_not_exist")

    assert "does_not_exist" in str(exc_info.value)


def test_missing_config_files_raise_config_error_with_path(tmp_path: Path) -> None:
    missing_models = tmp_path / "models.yaml"
    with pytest.raises(ConfigError) as models_exc:
        load_models_config(tmp_path)
    assert str(missing_models) in str(models_exc.value)

    missing_limits = tmp_path / "limits.yaml"
    with pytest.raises(ConfigError) as limits_exc:
        load_limits_config(tmp_path)
    assert str(missing_limits) in str(limits_exc.value)


def test_invalid_yaml_syntax_raises_config_error_with_path(tmp_path: Path) -> None:
    bad_file = tmp_path / "models.yaml"
    bad_file.write_text("profiles: [unclosed\n", encoding="utf-8")

    with pytest.raises(ConfigError) as exc_info:
        load_models_config(tmp_path)

    assert str(bad_file) in str(exc_info.value)
