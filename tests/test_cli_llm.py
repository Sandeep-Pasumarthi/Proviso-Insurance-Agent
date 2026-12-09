"""CLI tests for ``proviso llm ping``."""

from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from proviso import cli
from proviso.config import get_settings
from proviso.errors import LLMError

runner = CliRunner()
REPO_CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


def test_cli_llm_ping_stub_mode_exits_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROVISO_LLM__MODE", "stub")
    monkeypatch.setenv("PROVISO_LLM__CONFIG_DIR", str(REPO_CONFIG_DIR))
    get_settings.cache_clear()

    result = runner.invoke(cli.app, ["llm", "ping", "--role", "intake"])

    assert result.exit_code == 0
    assert "intake" in result.stdout
    assert "stub" in result.stdout
    assert "cost=$0.000000" in result.stdout


def test_cli_llm_ping_all_roles_in_stub_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROVISO_LLM__MODE", "stub")
    monkeypatch.setenv("PROVISO_LLM__CONFIG_DIR", str(REPO_CONFIG_DIR))
    get_settings.cache_clear()

    result = runner.invoke(cli.app, ["llm", "ping", "--role", "all"])

    assert result.exit_code == 0
    assert "intake" in result.stdout
    assert "adjudicator" in result.stdout
    assert "verifier" in result.stdout
    assert "Total (8 roles): cost=$0.000000" in result.stdout


def test_cli_llm_ping_unknown_role_exits_two(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROVISO_LLM__MODE", "stub")
    monkeypatch.setenv("PROVISO_LLM__CONFIG_DIR", str(REPO_CONFIG_DIR))
    get_settings.cache_clear()

    result = runner.invoke(cli.app, ["llm", "ping", "--role", "not_a_role"])

    assert result.exit_code == 2
    assert "Unknown LLM role" in result.stderr


def test_cli_llm_ping_missing_key_in_live_mode_exits_two(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PROVISO_LLM__MODE", "live")
    monkeypatch.setenv("PROVISO_LLM__PROFILE", "dev")
    monkeypatch.setenv("PROVISO_LLM__CONFIG_DIR", str(REPO_CONFIG_DIR))
    get_settings.cache_clear()

    result = runner.invoke(cli.app, ["llm", "ping", "--role", "intake"])

    assert result.exit_code == 2
    assert "PROVISO_OPENROUTER__API_KEY" in result.stderr


def test_cli_llm_ping_llm_error_exits_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROVISO_LLM__MODE", "stub")
    monkeypatch.setenv("PROVISO_LLM__CONFIG_DIR", str(REPO_CONFIG_DIR))
    get_settings.cache_clear()

    async def _raise_llm_error(*_args: Any, **_kwargs: Any) -> Any:
        raise LLMError("provider unreachable", service="openrouter")

    monkeypatch.setattr(cli, "_run_llm_ping", _raise_llm_error)

    result = runner.invoke(cli.app, ["llm", "ping", "--role", "intake"])

    assert result.exit_code == 1
    assert "provider unreachable" in result.stderr
