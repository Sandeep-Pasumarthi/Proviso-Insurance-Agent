"""CLI tests for `proviso config check` and `proviso config show`."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from proviso.cli import app
from proviso.config import get_settings

REPO_CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
runner = CliRunner()


def test_cli_config_check_exits_zero_in_stub_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROVISO_LLM__CONFIG_DIR", str(REPO_CONFIG_DIR))
    get_settings.cache_clear()

    result = runner.invoke(app, ["config", "check"])

    assert result.exit_code == 0
    assert "Config OK" in result.stdout
    assert "profile=dev" in result.stdout
    assert "adjudicator:" in result.stdout
    assert "verifier:" in result.stdout
    assert "fallbacks:" in result.stdout
    assert "Reranker:" in result.stdout
    assert "Embeddings: google:gemini-embedding-2" in result.stdout
    assert "Cost cap (dev): $0.05/claim" in result.stdout
    assert "Limits loaded: 13" in result.stdout


def test_cli_config_check_exits_two_in_live_dev_mode_without_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PROVISO_LLM__CONFIG_DIR", str(REPO_CONFIG_DIR))
    monkeypatch.setenv("PROVISO_LLM__MODE", "live")
    get_settings.cache_clear()

    result = runner.invoke(app, ["config", "check"])

    assert result.exit_code == 2
    assert "PROVISO_OPENROUTER__API_KEY" in result.stderr
    assert "PROVISO_GOOGLE__API_KEY" in result.stderr
    assert "PROVISO_LLM__MODE=stub" in result.stderr
    assert "Traceback" not in result.output


def test_cli_config_show_masks_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_or_value = "or-cli-secret-check-54321"
    fake_google_value = "gpaid-cli-secret-check-54321"
    monkeypatch.setenv("PROVISO_OPENROUTER__API_KEY", fake_or_value)
    monkeypatch.setenv("PROVISO_GOOGLE__API_KEY", fake_google_value)
    get_settings.cache_clear()

    result = runner.invoke(app, ["config", "show"])

    assert result.exit_code == 0
    for sensitive in (fake_or_value, fake_google_value):
        assert sensitive not in result.stdout
    assert "**********" in result.stdout

    parsed: object = json.loads(result.stdout)
    assert isinstance(parsed, dict)
    assert "google" in parsed
