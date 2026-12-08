"""Smoke tests for the Proviso package and CLI."""

from typer.testing import CliRunner

import proviso
from proviso.cli import app

runner = CliRunner()


def test_package_exposes_version() -> None:
    assert proviso.__version__
    assert proviso.__version__ != "0.0.0+unknown"


def test_cli_version_command() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert proviso.__version__ in result.output
