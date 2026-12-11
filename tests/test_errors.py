"""Unit tests for the Proviso typed exception hierarchy."""

from typing import cast

import pytest

from proviso.errors import (
    BudgetExceededError,
    ConfigError,
    DataIntegrityError,
    ExternalServiceError,
    LLMError,
    NotFoundError,
    ParseError,
    ProvisoError,
    RunLimitExceededError,
)

ALL_ERROR_CLASSES: tuple[type[ProvisoError], ...] = (
    ProvisoError,
    ConfigError,
    DataIntegrityError,
    ParseError,
    ExternalServiceError,
    LLMError,
    BudgetExceededError,
    RunLimitExceededError,
    NotFoundError,
)


def test_every_error_class_has_a_unique_code_and_expected_http_status() -> None:
    expected: dict[type[ProvisoError], tuple[str, int]] = {
        ProvisoError: ("proviso_error", 500),
        ConfigError: ("config_error", 500),
        DataIntegrityError: ("data_integrity_error", 409),
        ParseError: ("parse_error", 422),
        ExternalServiceError: ("external_service_error", 502),
        LLMError: ("llm_error", 502),
        BudgetExceededError: ("budget_exceeded", 409),
        RunLimitExceededError: ("run_limit_exceeded", 409),
        NotFoundError: ("not_found", 404),
    }

    assert set(ALL_ERROR_CLASSES) == set(expected)
    codes: list[str] = []
    for err_cls, (expected_code, expected_status) in expected.items():
        assert err_cls.code == expected_code
        assert err_cls.http_status == expected_status
        codes.append(err_cls.code)

    assert len(codes) == len(set(codes))


def test_config_error_m02_call_site_still_works() -> None:
    err = ConfigError("missing key")

    assert isinstance(err, ProvisoError)
    assert str(err) == "missing key"
    assert err.message == "missing key"
    assert err.code == "config_error"
    assert err.http_status == 500
    assert dict(err.details) == {}
    assert err.to_dict() == {
        "code": "config_error",
        "message": "missing key",
        "details": {},
    }


def test_data_integrity_error_code_status_and_details() -> None:
    err = DataIntegrityError(
        "clause hash mismatch",
        details={"clause_id": "SHAHLIP26045V042526/v4/4.1"},
    )

    assert isinstance(err, ProvisoError)
    assert err.code == "data_integrity_error"
    assert err.http_status == 409
    assert err.to_dict() == {
        "code": "data_integrity_error",
        "message": "clause hash mismatch",
        "details": {"clause_id": "SHAHLIP26045V042526/v4/4.1"},
    }


def test_parse_error_code_status_and_details() -> None:
    err = ParseError(
        "Docling conversion failed",
        details={"path": "broken.pdf", "status": "failure"},
    )

    assert isinstance(err, ProvisoError)
    assert err.code == "parse_error"
    assert err.http_status == 422
    assert err.to_dict() == {
        "code": "parse_error",
        "message": "Docling conversion failed",
        "details": {"path": "broken.pdf", "status": "failure"},
    }


def test_details_is_copied_and_read_only() -> None:
    original: dict[str, object] = {"claim_id": "clm-1", "attempt": 1}
    err = NotFoundError("claim not found", details=original)

    original["claim_id"] = "mutated"
    original["extra"] = "leak"

    assert err.details["claim_id"] == "clm-1"
    assert "extra" not in err.details

    with pytest.raises(TypeError):
        cast(dict[str, object], err.details)["claim_id"] = "overwrite"

    serialized = err.to_dict()
    assert serialized == {
        "code": "not_found",
        "message": "claim not found",
        "details": {"claim_id": "clm-1", "attempt": 1},
    }
    serialized_details = cast(dict[str, object], serialized["details"])
    serialized_details["claim_id"] = "changed"
    assert err.details["claim_id"] == "clm-1"


def test_external_service_and_llm_errors_track_service() -> None:
    upstream = ExternalServiceError("pinecone timeout", service="pinecone", details={"retry": 2})
    assert upstream.service == "pinecone"
    assert upstream.details["service"] == "pinecone"
    assert upstream.details["retry"] == 2

    llm_default = LLMError("invalid structured output")
    assert isinstance(llm_default, ExternalServiceError)
    assert llm_default.code == "llm_error"
    assert llm_default.http_status == 502
    assert llm_default.service == "llm"

    llm_named = LLMError("rate limited", service="openrouter", details={"status": 429})
    assert llm_named.service == "openrouter"
    assert llm_named.to_dict()["details"] == {"service": "openrouter", "status": 429}


def test_run_limit_exceeded_builds_message_and_exposes_attributes() -> None:
    err = RunLimitExceededError(
        "supervisor_max_decisions",
        15,
        16,
        details={"run_id": "run-42"},
    )

    assert err.code == "run_limit_exceeded"
    assert err.http_status == 409
    assert err.limit_name == "supervisor_max_decisions"
    assert err.limit_value == 15
    assert err.observed == 16
    assert "supervisor_max_decisions" in str(err)
    assert "16" in str(err)
    assert "15" in str(err)
    assert err.to_dict() == {
        "code": "run_limit_exceeded",
        "message": "Run limit 'supervisor_max_decisions' exceeded: observed 16 (limit 15)",
        "details": {
            "run_id": "run-42",
            "limit_name": "supervisor_max_decisions",
            "limit_value": 15,
            "observed": 16,
        },
    }


def test_budget_exceeded_and_cause_chaining() -> None:
    root = TimeoutError("socket read timed out")
    with pytest.raises(LLMError) as exc_info:
        raise LLMError("openrouter call timed out", service="openrouter") from root
    assert exc_info.value.__cause__ is root

    budget = BudgetExceededError("per-claim cap reached", details={"spent_usd": 0.051})
    assert budget.code == "budget_exceeded"
    assert budget.http_status == 409
    assert budget.details["spent_usd"] == 0.051
