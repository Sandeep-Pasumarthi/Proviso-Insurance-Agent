"""Unit tests for structured logging, contextvars propagation, and secret redaction."""

import asyncio
import json
import logging
from collections.abc import Iterator
from typing import cast

import pytest
import structlog
from pydantic import SecretStr

from proviso.config import load_settings
from proviso.observability import (
    bind_context,
    clear_context,
    configure_logging,
    get_logger,
    log_context,
    new_request_id,
    redact_secrets,
)


def _parse_json_lines(raw: str) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parsed: object = json.loads(stripped)
        assert isinstance(parsed, dict)
        records.append({str(k): v for k, v in cast(dict[object, object], parsed).items()})
    return records


@pytest.fixture(autouse=True)
def clean_logging_context() -> Iterator[None]:
    """Reset contextvars before and after every logging test."""
    clear_context()
    yield
    clear_context()


def test_json_output_in_dev_env(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("PROVISO_APP__ENV", "dev")
    settings = load_settings(_env_file=None)
    configure_logging(settings)

    req_id = new_request_id()
    bind_context(request_id=req_id, claim_id="clm-900")
    log = get_logger("proviso.test.json")
    log.info("claim.ingested", pages=4)

    captured = capsys.readouterr()
    assert captured.out == ""
    records = _parse_json_lines(captured.err)
    assert len(records) == 1
    record = records[0]
    assert record["event"] == "claim.ingested"
    assert record["level"] == "info"
    assert record["logger"] == "proviso.test.json"
    assert record["request_id"] == req_id
    assert record["claim_id"] == "clm-900"
    assert record["pages"] == 4
    timestamp = record["timestamp"]
    assert isinstance(timestamp, str)
    assert timestamp.endswith("Z")


def test_json_exception_uses_dict_tracebacks(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("PROVISO_APP__ENV", "dev")
    configure_logging(load_settings(_env_file=None))

    log = get_logger("proviso.test.exc")
    try:
        raise ValueError("bad policy number")
    except ValueError:
        log.exception("claim.failed")

    records = _parse_json_lines(capsys.readouterr().err)
    assert len(records) == 1
    assert records[0]["event"] == "claim.failed"
    assert records[0]["level"] == "error"
    raw_exception = records[0]["exception"]
    assert isinstance(raw_exception, list)
    exception_payload = cast(list[object], raw_exception)
    assert len(exception_payload) >= 1


def test_console_output_in_local_env(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("PROVISO_APP__ENV", "local")
    configure_logging(load_settings(_env_file=None))

    bind_context(claim_id="clm-local-1")
    log = get_logger("proviso.test.console")
    log.info("claim.preview", status="ok")

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "claim.preview" in captured.err
    assert "clm-local-1" in captured.err
    with pytest.raises(json.JSONDecodeError):
        json.loads(captured.err)


def test_stdlib_logs_are_routed_and_noisy_loggers_quieted(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("PROVISO_APP__ENV", "dev")
    configure_logging(load_settings(_env_file=None))

    bind_context(request_id="req-stdlib-1")
    logging.getLogger("httpx").info("suppressed debug chatter")
    logging.getLogger("third_party.sdk").warning("upstream_retry", extra={"attempt": 2})

    records = _parse_json_lines(capsys.readouterr().err)
    assert len(records) == 1
    record = records[0]
    assert record["event"] == "upstream_retry"
    assert record["logger"] == "third_party.sdk"
    assert record["level"] == "warning"
    assert record["request_id"] == "req-stdlib-1"
    assert record["attempt"] == 2


def test_redact_secrets_masks_keys_secretstr_and_nested_authorization() -> None:
    sample_api_val = "sk-or-live-value-999"
    sample_cred_val = "plain-secret-inside-secretstr"
    sample_auth_val = "Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig"
    sample_dsn_val = "postgresql://user:pass@host/db"

    with structlog.testing.capture_logs(processors=[redact_secrets]) as captured:
        get_logger("proviso.test.redact").info(
            "outbound.request",
            api_key=sample_api_val,
            opaque_value=SecretStr(sample_cred_val),
            headers={
                "Authorization": sample_auth_val,
                "Content-Type": "application/json",
            },
            nested_list=[{"postgres_dsn": sample_dsn_val}, SecretStr(sample_cred_val)],
            nested_tuple=(SecretStr(sample_cred_val), "safe"),
        )

    assert len(captured) == 1
    event = captured[0]
    assert event["api_key"] == "**********"
    assert event["opaque_value"] == "**********"
    headers = cast(dict[str, object], event["headers"])
    assert headers["Authorization"] == "**********"
    assert headers["Content-Type"] == "application/json"
    nested_list = cast(list[object], event["nested_list"])
    assert cast(dict[str, object], nested_list[0])["postgres_dsn"] == "**********"
    assert nested_list[1] == "**********"
    assert event["nested_tuple"] == ("**********", "safe")

    serialized = repr(event)
    for sensitive in (sample_api_val, sample_cred_val, sample_auth_val, sample_dsn_val):
        assert sensitive not in serialized


@pytest.mark.parametrize(
    ("key_name", "should_mask"),
    [
        ("api_key", True),
        ("public_key", True),
        ("secret_key", True),
        ("access_token", True),
        ("token", True),
        ("authorization", True),
        ("postgres_dsn", True),
        ("input_tokens", False),
        ("output_tokens", False),
        ("max_tokens", False),
        ("total_tokens", False),
        ("monkey", False),
        ("keyboard", False),
    ],
)
def test_redact_secrets_matches_whole_key_segments(
    key_name: str,
    should_mask: bool,
) -> None:
    sample_value = "example-value-123"
    with structlog.testing.capture_logs(processors=[redact_secrets]) as captured:
        get_logger("proviso.test.redact").info("check.redaction", **{key_name: sample_value})

    assert len(captured) == 1
    expected = "**********" if should_mask else sample_value
    assert captured[0][key_name] == expected


async def test_context_propagates_across_asyncio_gather(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("PROVISO_APP__ENV", "dev")
    configure_logging(load_settings(_env_file=None))
    log = get_logger("proviso.test.async")

    bind_context(run_id="run-parent-7")

    async def process_claim(claim_id: str) -> None:
        bind_context(claim_id=claim_id)
        await asyncio.sleep(0)
        log.info("worker.step", worker=claim_id)

    await asyncio.gather(process_claim("clm-A"), process_claim("clm-B"))
    log.info("parent.finished")

    records = _parse_json_lines(capsys.readouterr().err)
    assert len(records) == 3

    by_event_and_worker = {(record["event"], record.get("worker")): record for record in records}
    child_a = by_event_and_worker[("worker.step", "clm-A")]
    child_b = by_event_and_worker[("worker.step", "clm-B")]
    parent = by_event_and_worker[("parent.finished", None)]

    assert child_a["run_id"] == "run-parent-7"
    assert child_a["claim_id"] == "clm-A"

    assert child_b["run_id"] == "run-parent-7"
    assert child_b["claim_id"] == "clm-B"

    assert parent["run_id"] == "run-parent-7"
    assert "claim_id" not in parent


def test_log_context_restores_previous_values(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("PROVISO_APP__ENV", "dev")
    configure_logging(load_settings(_env_file=None))
    log = get_logger("proviso.test.context")

    bind_context(claim_id="clm-outer")
    with log_context(claim_id="clm-inner", user_id="usr-42"):
        log.info("inside")
    log.info("outside")

    records = _parse_json_lines(capsys.readouterr().err)
    assert len(records) == 2
    assert records[0]["claim_id"] == "clm-inner"
    assert records[0]["user_id"] == "usr-42"
    assert records[1]["claim_id"] == "clm-outer"
    assert "user_id" not in records[1]


def test_configure_logging_is_idempotent(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("PROVISO_APP__ENV", "dev")
    settings = load_settings(_env_file=None)

    configure_logging(settings)
    configure_logging(settings)
    configure_logging(settings)

    assert len(logging.getLogger().handlers) == 1
    get_logger("proviso.test.idempotent").info("single.event")

    records = _parse_json_lines(capsys.readouterr().err)
    assert len(records) == 1
    assert records[0]["event"] == "single.event"


def test_new_request_id_returns_unique_hex_strings() -> None:
    first = new_request_id()
    second = new_request_id()
    assert first != second
    assert len(first) == 32
    assert all(ch in "0123456789abcdef" for ch in first)
