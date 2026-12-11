"""Postgres 19 integration tests for ``proviso ingest parse`` (Docling monkeypatched).

Both tests are plain synchronous ``def`` functions: the Typer CLI entry point
owns its own event loop via ``run_async()``, so invoking ``CliRunner`` from an
``async def`` test would crash with ``RuntimeError: asyncio.run() cannot be
called from a running event loop``. Database reset and post-CLI queries run
through small sync helpers wrapping ``session_scope`` in ``run_async(...)``.
"""

import json
from pathlib import Path

import pytest
from sqlalchemy import select, text
from typer.testing import CliRunner

from proviso import cli
from proviso.config import Settings, get_settings
from proviso.errors import ParseError
from proviso.ingest import (
    BBox,
    Block,
    BlockLabel,
    PageQuality,
    ParsedDocument,
    QualityReport,
    Span,
    StageTimings,
    TableBlock,
    TableCell,
    add_corpus_document,
)
from proviso.store import (
    DocKind,
    IngestionRun,
    IngestionRunKind,
    IngestionRunStatus,
    PolicyProduct,
    SourceDocument,
    dispose_engine,
    require_postgres_dsn,
    run_async,
    session_scope,
)
from tests.helpers import make_simple_pdf, strip_ansi

pytestmark = pytest.mark.integration

runner = CliRunner()

_TRUNCATE_SQL = text(
    "TRUNCATE TABLE ingestion_run, clause, source_document, policy_product RESTART IDENTITY CASCADE"
)


def _a4_bbox(left: float, top: float, right: float, bottom: float) -> BBox:
    return BBox(left=left, top=top, right=right, bottom=bottom, page_width=595.0, page_height=842.0)


def _reset_tables(settings: Settings) -> None:
    """Truncate core tables synchronously via ``run_async`` before a CLI test."""
    dsn = require_postgres_dsn(settings)

    async def _truncate() -> None:
        try:
            async with session_scope(settings) as session:
                await session.execute(_TRUNCATE_SQL)
        finally:
            await dispose_engine(dsn)

    run_async(_truncate())


def _fetch_parse_rows(
    settings: Settings,
) -> tuple[list[PolicyProduct], list[SourceDocument], list[IngestionRun]]:
    """Query persisted products, source documents, and ingestion runs synchronously."""
    dsn = require_postgres_dsn(settings)

    async def _query() -> tuple[list[PolicyProduct], list[SourceDocument], list[IngestionRun]]:
        try:
            async with session_scope(settings) as session:
                products = list((await session.execute(select(PolicyProduct))).scalars().all())
                docs = list((await session.execute(select(SourceDocument))).scalars().all())
                runs = list((await session.execute(select(IngestionRun))).scalars().all())
                return products, docs, runs
        finally:
            await dispose_engine(dsn)

    return run_async(_query())


def _fixture_parsed_doc(sha256: str) -> ParsedDocument:
    snapshots = {
        "layout": "docling-project/docling-layout-heron@8f39ad3c0b4c",
        "tableformer": "docling-project/docling-models@abcdef123456",
    }
    quality = QualityReport(
        non_furniture_coverage=0.991,  # below 99.5% -> triggers warning mark in CLI
        pdf_non_furniture_chars=1000,
        covered_pdf_chars=991,
        insertion_rate=0.0,
        untraceable_chars=0,
        agrees_with_docling_share=0.98,
        n_control=0,
        n_private_use=0,
        n_map_errors=0,
        furniture_removed_total=2,
        furniture_by_reason={"docling_label": 1, "page_number": 1},
        furniture_samples=("Star Health Insurance", "Page 1 of 2"),
        furniture_leak_blocks=0,
        furniture_leak_pct=0.0,
        textless_pages=(),
        garbled_pages=(),
        ocr_regions=0,
        blocks_by_label={"heading": 1, "text": 1, "table": 1},
        tables=1,
        table_cells=4,
        short_cells_vs_docling=0,
        timings=StageTimings(
            preflight_s=0.05,
            docling_s=1.10,
            textlayer_s=0.08,
            furniture_s=0.02,
            total_s=1.25,
        ),
        multi_claimed_chars=0,
        model_snapshots=snapshots,
        pages=(
            PageQuality(
                page=1,
                pdf_non_furniture_chars=500,
                covered_pdf_chars=499,
                non_furniture_coverage=0.998,
                pdf_region_canonical_chars=499,
                untraceable_chars=0,
                insertion_rate=0.0,
                regions_total=2,
                regions_agreeing=2,
                agrees_with_docling_share=1.0,
                n_control=0,
                n_private_use=0,
                n_map_errors=0,
                textless=False,
                garbled=False,
                ocr_regions=0,
                multi_claimed_chars=0,
            ),
            PageQuality(
                page=2,
                pdf_non_furniture_chars=500,
                covered_pdf_chars=485,
                non_furniture_coverage=0.97,  # below 98% -> triggers per-page warning mark
                pdf_region_canonical_chars=485,
                untraceable_chars=0,
                insertion_rate=0.0,
                regions_total=4,
                regions_agreeing=4,
                agrees_with_docling_share=1.0,
                n_control=0,
                n_private_use=0,
                n_map_errors=0,
                textless=False,
                garbled=False,
                ocr_regions=0,
                multi_claimed_chars=0,
            ),
        ),
    )
    tbl_bbox = _a4_bbox(54, 200, 540, 320)
    return ParsedDocument(
        sha256=sha256,
        page_count=2,
        blocks=(
            Block(
                block_id="b00000",
                label=BlockLabel.HEADING,
                text="4. Coverage",
                docling_text="4. Coverage",
                spans=(Span(page=1, bbox=_a4_bbox(54, 120, 540, 160)),),
                font_size=14.0,
                is_bold=True,
            ),
            Block(
                block_id="b00001",
                label=BlockLabel.TEXT,
                text="4.1 pre-authorization and Pre-Existing Disease cover.",
                docling_text="4.1 pre- authorization and Pre-Existing Disease cover.",
                spans=(Span(page=1, bbox=_a4_bbox(54, 180, 540, 240)),),
                font_size=11.0,
                is_bold=False,
            ),
            Block(
                block_id="b00002",
                label=BlockLabel.TABLE,
                text="[Table t0000: 2x2]",
                docling_text="[Table t0000: 2x2]",
                spans=(Span(page=2, bbox=tbl_bbox),),
            ),
        ),
        tables=(
            TableBlock(
                table_id="t0000",
                spans=(Span(page=2, bbox=tbl_bbox),),
                cells=(
                    TableCell(
                        row=0,
                        col=0,
                        row_span=1,
                        col_span=1,
                        is_col_header=True,
                        is_row_header=False,
                        bbox=_a4_bbox(54, 200, 260, 240),
                        page=2,
                        text="Benefit",
                        docling_text="Benefit",
                    ),
                    TableCell(
                        row=0,
                        col=1,
                        row_span=1,
                        col_span=1,
                        is_col_header=True,
                        is_row_header=False,
                        bbox=_a4_bbox(260, 200, 540, 240),
                        page=2,
                        text="Cap",
                        docling_text="Cap",
                    ),
                    TableCell(
                        row=1,
                        col=0,
                        row_span=1,
                        col_span=1,
                        is_col_header=False,
                        is_row_header=False,
                        bbox=_a4_bbox(54, 240, 260, 280),
                        page=2,
                        text="Room Rent",
                        docling_text="Room Rent",
                    ),
                    TableCell(
                        row=1,
                        col=1,
                        row_span=1,
                        col_span=1,
                        is_col_header=False,
                        is_row_header=False,
                        bbox=_a4_bbox(260, 240, 540, 280),
                        page=2,
                        text="Rs. 5,000/-",
                        docling_text="Rs. 5,000/-",
                    ),
                ),
            ),
        ),
        textless_pages=(),
        garbled_pages=(),
        device="cpu",
        docling_version="2.158.0",
        model_snapshots=snapshots,
        cache_hit=False,
        docling_cache_hit=False,
        elapsed_s=1.25,
        quality=quality,
    )


def test_ingest_parse_persists_product_source_doc_quality_report_and_dump(
    postgres_dsn: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_dir = tmp_path / "data" / "raw"
    manifest_path = tmp_path / "data" / "corpus" / "manifest.yaml"
    pdf_path = make_simple_pdf(
        raw_dir / "arogya.pdf",
        pages=2,
        label="Arogya",
        extra_lines=("UIN: SHAHLIP26045V042526",),
    )
    added = add_corpus_document(
        pdf_path,
        manifest_path=manifest_path,
        raw_dir=raw_dir,
        uin="SHAHLIP26045V042526",
        version="v4",
        insurer="Star Health",
        product_name="Arogya Sanjeevani Policy",
        doc_kind=DocKind.WORDING,
        source_url="https://www.starhealth.in/downloads/arogya.pdf",
        irdai_standard_product=True,
    )

    fixture_doc = _fixture_parsed_doc(added.document.sha256)

    def _fake_parse_pdf(
        _path: Path,
        *,
        settings: object,
        use_cache: bool = True,
    ) -> ParsedDocument:
        del settings, use_cache
        return fixture_doc

    monkeypatch.setattr(cli, "parse_pdf", _fake_parse_pdf)
    monkeypatch.setenv("PROVISO_POSTGRES__DSN", postgres_dsn)
    get_settings.cache_clear()
    settings = get_settings()
    _reset_tables(settings)

    dump_path = tmp_path / "dump.json"
    result = runner.invoke(
        cli.app,
        ["ingest", "parse", "SHAHLIP26045V042526", "--dump", str(dump_path)],
    )
    assert result.exit_code == 0, strip_ansi(result.stderr)
    out = strip_ansi(result.stdout)
    assert "SHAHLIP26045V042526" in out
    assert "Non-furniture coverage" in out
    assert "\u26a0" in out
    assert "p2" in out

    # Inspect dumped JSON.
    dumped = json.loads(dump_path.read_text(encoding="utf-8"))
    assert dumped["page_count"] == 2
    assert dumped["model_snapshots"] == fixture_doc.model_snapshots
    assert dumped["quality"]["model_snapshots"] == fixture_doc.model_snapshots
    assert dumped["quality"]["non_furniture_coverage"] == 0.991
    assert any("pre-authorization and Pre-Existing" in b["text"] for b in dumped["blocks"])

    # Verify Postgres rows: policy_product, source_document (parsed_at set), ingestion_run.
    products, docs, runs = _fetch_parse_rows(settings)

    assert len(products) == 1
    assert products[0].uin == "SHAHLIP26045V042526"
    assert products[0].irdai_standard_product is True

    assert len(docs) == 1
    assert docs[0].sha256 == added.document.sha256
    assert docs[0].parsed_at is not None

    assert len(runs) == 1
    assert runs[0].kind == IngestionRunKind.PARSE
    assert runs[0].status == IngestionRunStatus.SUCCEEDED
    assert runs[0].counts["pages"] == 2
    assert runs[0].counts["furniture_removed"] == 2
    assert runs[0].counts["tables"] == 1
    assert runs[0].counts["table_cells"] == 4
    assert runs[0].counts["model_snapshots"] == fixture_doc.model_snapshots
    assert runs[0].counts["quality"]["model_snapshots"] == fixture_doc.model_snapshots
    assert runs[0].counts["quality"]["non_furniture_coverage"] == 0.991
    assert runs[0].counts["quality"]["multi_claimed_chars"] == 0
    assert runs[0].counts["quality"]["timings"]["total_s"] == 1.25


def test_ingest_parse_records_failed_run_when_parser_raises(
    postgres_dsn: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_dir = tmp_path / "data" / "raw"
    manifest_path = tmp_path / "data" / "corpus" / "manifest.yaml"
    pdf_path = make_simple_pdf(
        raw_dir / "broken.pdf",
        pages=1,
        label="Broken",
        extra_lines=("UIN: HDFHLIP26058V082526",),
    )
    add_corpus_document(
        pdf_path,
        manifest_path=manifest_path,
        raw_dir=raw_dir,
        uin="HDFHLIP26058V082526",
        version="v8",
        insurer="HDFC ERGO",
        product_name="my: Optima Secure",
        doc_kind=DocKind.WORDING,
        source_url="https://www.hdfcergo.com/docs/optima.pdf",
    )

    def _boom(*_args: object, **_kwargs: object) -> ParsedDocument:
        raise ParseError("simulated TableFormer crash")

    monkeypatch.setattr(cli, "parse_pdf", _boom)
    monkeypatch.setenv("PROVISO_POSTGRES__DSN", postgres_dsn)
    get_settings.cache_clear()
    settings = get_settings()
    _reset_tables(settings)

    result = runner.invoke(cli.app, ["ingest", "parse", "HDFHLIP26058V082526"])
    assert result.exit_code == 1
    assert "simulated TableFormer crash" in strip_ansi(result.stderr)

    _, _, runs = _fetch_parse_rows(settings)
    assert len(runs) == 1
    assert runs[0].kind == IngestionRunKind.PARSE
    assert runs[0].status == IngestionRunStatus.FAILED
    assert runs[0].error is not None
    assert "simulated TableFormer crash" in runs[0].error
