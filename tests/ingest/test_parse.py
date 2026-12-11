"""Unit tests for two-layer cache keys, deterministic model identity, provenance, and ParseError."""

import inspect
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
    TABLEFORMER_REPO_ID,
    TABLEFORMER_REVISION,
    build_docling_cache_key,
    build_parsed_cache_key,
    clear_glyph_cache,
    get_model_identity,
    parse_pdf,
    pipeline_options_fingerprint,
    resolve_model_snapshots,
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
    m1 = {
        "layout": "docling-project/docling-layout-heron@main",
        "tableformer": "docling-project/docling-models@v2.3.0",
    }
    m2 = {
        "layout": "docling-project/docling-layout-egret-large@main",
        "tableformer": "docling-project/docling-models@v2.3.0",
    }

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


def test_tableformer_constants_match_installed_docling() -> None:
    """Fail loudly if a Docling upgrade changes TableFormer's HF repo or tag."""
    from docling.models.stages.table_structure import table_structure_model

    source = inspect.getsource(table_structure_model)
    assert TABLEFORMER_REPO_ID in source
    assert TABLEFORMER_REVISION in source


def test_get_model_identity_is_independent_of_hf_download_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    settings = IngestSettings(cache_dir=tmp_path / "cache")

    before = get_model_identity(settings)
    assert before == {
        "layout": "docling-project/docling-layout-heron@main",
        "tableformer": f"{TABLEFORMER_REPO_ID}@{TABLEFORMER_REVISION}",
    }
    assert resolve_model_snapshots(settings) == {}

    # Simulate Docling downloading both repos into HF_HOME between calls:
    # layout tracks refs/main, TableFormer tracks the git tag refs/v2.3.0.
    hub_dir = tmp_path / "hub"
    layout_repo = hub_dir / "models--docling-project--docling-layout-heron"
    (layout_repo / "refs").mkdir(parents=True)
    (layout_repo / "refs" / "main").write_text(
        "8f39ad3c0b4c1111222233334444555566667777\n",
        encoding="utf-8",
    )
    (layout_repo / "snapshots" / "8f39ad3c0b4c1111222233334444555566667777").mkdir(parents=True)

    table_repo = hub_dir / "models--docling-project--docling-models"
    (table_repo / "refs").mkdir(parents=True)
    (table_repo / "refs" / TABLEFORMER_REVISION).write_text(
        "abcdef1234569999888877776666555544443333\n",
        encoding="utf-8",
    )
    (table_repo / "snapshots" / "abcdef1234569999888877776666555544443333").mkdir(parents=True)

    after = get_model_identity(settings)
    assert after == before

    # Provenance resolves both branch (main) and tag (v2.3.0) snapshots after download.
    assert resolve_model_snapshots(settings) == {
        "layout": "docling-project/docling-layout-heron@8f39ad3c0b4c",
        "tableformer": "docling-project/docling-models@abcdef123456",
    }


def test_resolve_model_snapshots_single_snapshot_dir_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    settings = IngestSettings(cache_dir=tmp_path / "cache")

    table_repo = tmp_path / "hub" / "models--docling-project--docling-models"
    (table_repo / "snapshots" / "11223344556677889900aabbccddeeff00112233").mkdir(parents=True)
    assert resolve_model_snapshots(settings) == {
        "tableformer": "docling-project/docling-models@112233445566",
    }

    # Ambiguous multiple snapshot dirs without refs/<revision> must not guess.
    (table_repo / "snapshots" / "ffeeddccbbaa0099887766554433221100ffeedd").mkdir(parents=True)
    assert resolve_model_snapshots(settings) == {}


def test_get_model_identity_artifacts_path_hashes_file_names_and_sizes(
    tmp_path: Path,
) -> None:
    artifacts = tmp_path / "artifacts"
    weights = artifacts / "tableformer" / "weights.bin"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"1234")

    settings = IngestSettings(cache_dir=tmp_path / "cache", artifacts_path=artifacts)
    first = get_model_identity(settings)
    assert first["source"] == "artifacts_path"
    assert resolve_model_snapshots(settings) == {
        "artifacts_path": f"artifacts@{first['artifacts_hash']}",
    }

    # Changing a file's size changes the hash even when directory/file names stay identical.
    weights.write_bytes(b"12345678")
    resized = get_model_identity(settings)
    assert resized["artifacts_hash"] != first["artifacts_hash"]

    # Adding another file also changes the hash.
    (artifacts / "tableformer" / "config.json").write_text("{}", encoding="utf-8")
    added = get_model_identity(settings)
    assert added["artifacts_hash"] != resized["artifacts_hash"]


def test_parse_pdf_two_layer_cache_postproc_bump_does_not_rerun_docling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_glyph_cache()
    hf_home = tmp_path / "hf_home"
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.setenv("HF_HOME", str(hf_home))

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
            # Simulate first-time model downloads happening during Docling conversion:
            # the 2nd parse must still hit the cache even though HF_HOME was empty before.
            layout_ref = (
                hf_home / "hub" / "models--docling-project--docling-layout-heron" / "refs" / "main"
            )
            layout_ref.parent.mkdir(parents=True, exist_ok=True)
            layout_ref.write_text("8f39ad3c0b4c1111222233334444555566667777\n", encoding="utf-8")
            table_ref = (
                hf_home
                / "hub"
                / "models--docling-project--docling-models"
                / "refs"
                / TABLEFORMER_REVISION
            )
            table_ref.parent.mkdir(parents=True, exist_ok=True)
            table_ref.write_text("abcdef1234569999888877776666555544443333\n", encoding="utf-8")
            return SimpleNamespace(status="success", document=fake_doc)

    def _fake_device(_requested: IngestDevice) -> str:
        return "cpu"

    def _fake_converter(_settings: IngestSettings) -> _FakeConverter:
        return _FakeConverter()

    monkeypatch.setattr(parse_mod, "_detect_runtime_device", _fake_device)
    monkeypatch.setattr(parse_mod, "build_converter", _fake_converter)

    expected_snapshots = {
        "layout": "docling-project/docling-layout-heron@8f39ad3c0b4c",
        "tableformer": "docling-project/docling-models@abcdef123456",
    }

    # 1. Cold run: Layer 1 miss + Layer 2 miss -> runs Docling, resolves provenance after convert.
    first = parse_pdf(pdf_path, settings=settings, use_cache=True)
    assert docling_calls == 1
    assert first.cache_hit is False
    assert first.docling_cache_hit is False
    assert first.model_snapshots == expected_snapshots
    assert first.textless_pages == (2,)
    assert first.quality is not None
    assert first.quality.model_snapshots == expected_snapshots
    assert first.quality.non_furniture_coverage is not None
    assert first.quality.non_furniture_coverage >= 0.99
    assert first.quality.insertion_rate == 0.0
    assert first.blocks[0].text_source == "pdf"
    assert "Cached Policy" in first.blocks[0].text

    # 2. Warm run: Layer 2 hit even though HF_HOME was empty before call 1 and populated after!
    second = parse_pdf(pdf_path, settings=settings, use_cache=True)
    assert docling_calls == 1
    assert second.cache_hit is True
    assert second.docling_cache_hit is True
    assert second.model_snapshots == expected_snapshots
    assert second.textless_pages == (2,)

    # 3. Bump POSTPROC_VERSION: Layer 1 hit + Layer 2 miss -> does NOT re-run Docling!
    monkeypatch.setattr(parse_mod, "POSTPROC_VERSION", f"{parse_mod.POSTPROC_VERSION}-next")
    third = parse_pdf(pdf_path, settings=settings, use_cache=True)
    assert docling_calls == 1
    assert third.cache_hit is False
    assert third.docling_cache_hit is True
    assert third.model_snapshots == expected_snapshots
    assert third.quality is not None
    assert third.quality.model_snapshots == expected_snapshots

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
