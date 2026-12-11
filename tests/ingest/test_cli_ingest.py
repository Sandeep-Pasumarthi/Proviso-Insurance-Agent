"""CLI unit tests for ``proviso corpus`` and ``proviso ingest`` (ANSI-stripped)."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from proviso import cli
from proviso.config import get_settings
from tests.helpers import make_simple_pdf, strip_ansi

runner = CliRunner()
_FAKE_DSN = "postgresql+psycopg://proviso:devonly@localhost:5432/proviso"


def test_corpus_add_list_and_verify_cli_flow(tmp_path: Path) -> None:
    pdf_path = make_simple_pdf(
        tmp_path / "downloads" / "arogya.pdf",
        pages=2,
        label="Arogya",
        extra_lines=("UIN: SHAHLIP26045V042526",),
    )
    get_settings.cache_clear()

    add_res = runner.invoke(
        cli.app,
        [
            "corpus",
            "add",
            str(pdf_path),
            "--uin",
            "SHAHLIP26045V042526",
            "--version",
            "v4",
            "--insurer",
            "Star Health",
            "--product",
            "Arogya Sanjeevani Policy",
            "--doc-kind",
            "wording",
            "--url",
            "https://www.starhealth.in/downloads/arogya.pdf",
            "--standard",
        ],
    )
    assert add_res.exit_code == 0
    stdout = strip_ansi(add_res.stdout)
    assert "SHAHLIP26045V042526" in stdout
    assert "added" in stdout

    # Second add with identical file is idempotent ("unchanged").
    repeat_res = runner.invoke(
        cli.app,
        [
            "corpus",
            "add",
            str(pdf_path),
            "--uin",
            "SHAHLIP26045V042526",
            "--version",
            "v4",
            "--insurer",
            "Star Health",
            "--product",
            "Arogya Sanjeevani Policy",
            "--doc-kind",
            "wording",
            "--url",
            "https://www.starhealth.in/downloads/arogya.pdf",
        ],
    )
    assert repeat_res.exit_code == 0
    assert "unchanged" in strip_ansi(repeat_res.stdout)

    list_res = runner.invoke(cli.app, ["corpus", "list"])
    assert list_res.exit_code == 0
    assert "SHAHLIP26045V042526" in strip_ansi(list_res.stdout)

    verify_ok = runner.invoke(cli.app, ["corpus", "verify"])
    assert verify_ok.exit_code == 0
    verify_stdout = strip_ansi(verify_ok.stdout)
    assert "SHAHLIP26045V042526" in verify_stdout
    assert "verified" in verify_stdout

    # Dropping an untracked PDF into data/raw causes verify to exit 1.
    make_simple_pdf(tmp_path / "data" / "raw" / "extra.pdf", pages=1)
    verify_bad = runner.invoke(cli.app, ["corpus", "verify"])
    assert verify_bad.exit_code == 1
    assert "extra.pdf" in strip_ansi(verify_bad.stderr)


def test_corpus_add_rejects_uin_mismatch_unless_overridden(tmp_path: Path) -> None:
    wrong_cis = make_simple_pdf(
        tmp_path / "downloads" / "nia_cis.pdf",
        pages=2,
        label="NIA CIS",
        extra_lines=("UIN: NIAHLIP25040V082425",),
    )
    get_settings.cache_clear()

    base_args = [
        "corpus",
        "add",
        str(wrong_cis),
        "--uin",
        "NIAHLIP25040V102425",
        "--version",
        "v10",
        "--insurer",
        "The New India Assurance Co. Ltd.",
        "--product",
        "New India Mediclaim Policy",
        "--doc-kind",
        "cis",
        "--url",
        "https://www.newindia.co.in/cis.pdf",
    ]
    rejected = runner.invoke(cli.app, base_args)
    assert rejected.exit_code == 2
    assert "NIAHLIP25040V082425" in strip_ansi(rejected.stderr)

    allowed = runner.invoke(cli.app, [*base_args, "--allow-uin-mismatch"])
    assert allowed.exit_code == 0
    assert "added" in strip_ansi(allowed.stdout)


def test_ingest_parse_exits_two_when_dsn_missing() -> None:
    get_settings.cache_clear()
    result = runner.invoke(cli.app, ["ingest", "parse", "SHAHLIP26045V042526"])
    assert result.exit_code == 2
    assert "PROVISO_POSTGRES__DSN" in strip_ansi(result.stderr)


def test_ingest_parse_exits_one_when_uin_not_in_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest_path = tmp_path / "data" / "corpus" / "manifest.yaml"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text("documents: []\n", encoding="utf-8")

    monkeypatch.setenv("PROVISO_POSTGRES__DSN", _FAKE_DSN)
    get_settings.cache_clear()

    result = runner.invoke(cli.app, ["ingest", "parse", "MISSINGUIN000"])
    assert result.exit_code == 1
    assert "MISSINGUIN000" in strip_ansi(result.stderr)
