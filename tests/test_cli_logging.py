"""CLI tests for structured logging, request_id binding, and invalid-config handling."""

import json
from typing import cast

import pytest
from typer.testing import CliRunner

from proviso import __version__
from proviso.cli import app
from proviso.config import get_settings

runner = CliRunner()


def _parse_json_object(raw: str) -> dict[str, object]:
    parsed: object = json.loads(raw)
    assert isinstance(parsed, dict)
    return {str(k): v for k, v in cast(dict[object, object], parsed).items()}


def test_cli_version_emits_clean_stdout_and_json_log_on_stderr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PROVISO_APP__ENV", "dev")
    get_settings.cache_clear()

    result = runner.invoke(app, ["version"])

    assert result.exit_code == 0
    assert result.stdout.strip() == f"proviso {__version__}"

    stderr_lines = [line for line in result.stderr.splitlines() if line.strip()]
    assert len(stderr_lines) == 1
    payload = _parse_json_object(stderr_lines[0])
    assert payload["event"] == "cli.version"
    assert payload["version"] == __version__
    assert payload["level"] == "info"
    assert payload["logger"] == "proviso.cli"
    request_id = payload["request_id"]
    assert isinstance(request_id, str)
    assert len(request_id) == 32


def test_cli_callback_exits_two_on_invalid_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PROVISO_LANGFUSE__PUBLIC_KEY", "pk-lf-only-one-key")
    get_settings.cache_clear()

    result = runner.invoke(app, ["config", "show"])

    assert result.exit_code == 2
    assert "PROVISO_LANGFUSE__SECRET_KEY" in result.stderr
    assert "Traceback" not in result.output
