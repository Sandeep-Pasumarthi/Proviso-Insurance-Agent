"""Unit tests for two-layer cache keys, POSTPROC_VERSION invalidation, QualityReport, and ParseError."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from docling_core.types.doc.base import BoundingBox, CoordOrigin, Size
from docling_core.types.doc.common.reference import ProvenanceItem
from docling_core.types.doc.document import DoclingDocument
from docling_core.types.doc.labels import DocItemLabel

from proviso.config import IngestDevice, IngestSettings
from proviso.errors import ConfigError, ParseError
from proviso.ingest import (
    build_docling_cache_key,
    build_parsed_cache_key,
    clear_glyph_cache,
    parse_pdf,
    pipeline_options_fingerprint,
)
from proviso.ingest import parse as parse_mod
from tests.helpers import make_simple_pdf


def test_layer1_and_layer2_cache_key_composition() -> None:
    s_default = IngestSettings()
    s_fast = IngestSettings(table_mode="fast")
    s_ocr_off = IngestSettings(ocr="off")
    s_more_threads = IngestSettings(num_threads=12)

    # num_threads does not affect output, so its fingerprint stays identical.
    assert pipeline_options_fingerprint(s_default) == pipeline_options_fingerprint(s_more_threads)
    assert pipeline_options_fingerprint(s_default) != pipeline_options_fingerprint(s_fast)
    assert pipeline_options_fingerprint(s_default) != pipeline_options_fingerprint(s_ocr_off)

    v1 = {
        "docling": "2.158.0",
        "docling-core": "2.110.0",
        "docling-parse": "7.29.0",
        "docling-ibm-models": "3.10.0",
    }
    v2 = {**v1, "docling-parse": "7.30.0"}
    m1 = {"layout": "heron:abc123", "tableformer": "models:def456"}
    m2 = {"layout": "heron:999999", "tableformer": "models:def456"}

    k1 = build_docling_cache_key("a" * 64, s_default, versions=v1, model_identity=m1)
    k_sha = build_docling_cache_key("b" * 64, s_default, versions=v1, model_identity=m1)
    k_ver = build_docling_cache_key("a" * 64, s_default, versions=v2, model_identity=m1)
    k_mod = build_docling_cache_key("a" * 64, s_default, versions=v1, model_identity=m2)
    k_opt = build_docling_cache_key("a" * 64, s_fast, versions=v1, model_identity=m1)
    assert len({k1, k_sha, k_ver, k_mod, k_opt}) == 5

    p1 = build_parsed_cache_key("1" * 64, postproc_version="1", pypdfium2_version="5.15.2")
    p_l1 = build_parsed_cache_key("2" * 64, postproc_version="1", pypdfium2_version="5.15.2")
    p_pp = build_parsed_cache_key("1" * 64, postproc_version="2", pypdfium2_version="5.15.2")
    p_pf = build_parsed_cache_key("1" * 64, postproc_version="1", pypdfium2_version="5.16.0")
    assert len({p1, p_l1, p_pp, p_pf}) == 4


def test_parse_pdf_two_layer_cache_postproc_bump_does_not_rerun_docling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_glyph_cache()
    pdf_path = make_simple_pdf(
        tmp_path / "policy.pdf",
        pages=3,
        label="Cached Policy",
        blank_pages=(2,),
    )
    settings = IngestSettings(cache_dir=tmp_path / "cache")

    fake_doc = DoclingDocument(name="policy")
    fake_doc.add_page(page_no=1, size=Size(width=595.0, height=842.0))
    fake_doc.add_page(page_no=2, size=Size(width=595.0, height=842.0))
    fake_doc.add_page(page_no=3, size=Size(width=595.0, height=842.0))
    prov_p1 = ProvenanceItem(
        page_no=1,
        bbox=BoundingBox(l=60.0, t=790.0, r=520.0, b=750.0, coord_origin=CoordOrigin.BOTTOMLEFT),
        charspan=(0, 38),
    )
    prov_p3 = ProvenanceItem(
        page_no=3,
        bbox=BoundingBox(l=60.0, t=790.0, r=520.0, b=750.0, coord_origin=CoordOrigin.BOTTOMLEFT),
        charspan=(0, 38),
    )
    fake_doc.add_text(
        label=DocItemLabel.TEXT,
        text="Cached Policy - Policy Wording - Page 1 of 3",
        prov=prov_p1,
    )
    fake_doc.add_text(
        label=DocItemLabel.TEXT,
        text="Cached Policy - Policy Wording - Page 3 of 3",
        prov=prov_p3,
    )

    docling_calls = 0

    class _FakeConverter:
        def convert(self, _path: Path, *, raises_on_error: bool = False) -> object:
            nonlocal docling_calls
            del raises_on_error
            docling_calls += 1
            return SimpleNamespace(status="success", document=fake_doc)

    def _fake_device(_requested: IngestDevice) -> str:
        return "cpu"

    def _fake_converter(_settings: IngestSettings) -> _FakeConverter:
        return _FakeConverter()

    monkeypatch.setattr(parse_mod, "_detect_runtime_device", _fake_device)
    monkeypatch.setattr(parse_mod, "build_converter", _fake_converter)

    # 1. Cold run: Layer 1 miss + Layer 2 miss -> runs Docling and writes both layers.
    first = parse_pdf(pdf_path, settings=settings, use_cache=True)
    assert docling_calls == 1
    assert first.cache_hit is False
    assert first.docling_cache_hit is False
    assert first.textless_pages == (2,)
    assert first.quality is not None
    assert first.quality.non_furniture_coverage is not None
    assert first.quality.non_furniture_coverage >= 0.99
    assert first.quality.insertion_rate == 0.0
    assert first.blocks[0].text_source == "pdf"
    assert "Cached Policy" in first.blocks[0].text

    # 2. Warm run: Layer 2 hit -> skips both Docling and post-processing.
    second = parse_pdf(pdf_path, settings=settings, use_cache=True)
    assert docling_calls == 1
    assert second.cache_hit is True
    assert second.docling_cache_hit is True
    assert second.textless_pages == (2,)

    # 3. Bump POSTPROC_VERSION: Layer 1 hit + Layer 2 miss -> does NOT re-run Docling!
    monkeypatch.setattr(parse_mod, "POSTPROC_VERSION", "2")
    third = parse_pdf(pdf_path, settings=settings, use_cache=True)
    assert docling_calls == 1
    assert third.cache_hit is False
    assert third.docling_cache_hit is True
    assert third.quality is not None

    # 4. use_cache=False bypasses both layers and re-runs Docling.
    fourth = parse_pdf(pdf_path, settings=settings, use_cache=False)
    assert docling_calls == 2
    assert fourth.cache_hit is False
    assert fourth.docling_cache_hit is False


def test_parse_pdf_non_success_status_raises_parse_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_path = make_simple_pdf(tmp_path / "bad.pdf", pages=1)
    settings = IngestSettings(cache_dir=tmp_path / "cache")

    class _FailingConverter:
        def convert(self, _path: Path, *, raises_on_error: bool = False) -> object:
            del raises_on_error
            return SimpleNamespace(status="partial_success", errors=["page 1 failed"])

    def _fake_device(_requested: IngestDevice) -> str:
        return "cpu"

    def _failing_converter(_settings: IngestSettings) -> _FailingConverter:
        return _FailingConverter()

    monkeypatch.setattr(parse_mod, "_detect_runtime_device", _fake_device)
    monkeypatch.setattr(parse_mod, "build_converter", _failing_converter)

    with pytest.raises(ParseError) as exc_info:
        parse_pdf(pdf_path, settings=settings)

    assert exc_info.value.code == "parse_error"
    assert exc_info.value.details["status"] == "partial_success"


def test_parse_pdf_missing_file_raises_config_error(tmp_path: Path) -> None:
    settings = IngestSettings(cache_dir=tmp_path / "cache")
    with pytest.raises(ConfigError):
        parse_pdf(tmp_path / "missing.pdf", settings=settings)
