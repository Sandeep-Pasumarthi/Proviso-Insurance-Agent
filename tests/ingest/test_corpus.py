"""Unit tests for the corpus manifest, hashing, idempotent add, and verification."""

from pathlib import Path

import pytest
import structlog.testing

from proviso.errors import ConfigError, DataIntegrityError, NotFoundError, ParseError
from proviso.ingest import (
    CorpusDocument,
    CorpusManifest,
    add_corpus_document,
    count_pdf_pages,
    extract_pdf_uins,
    load_manifest,
    save_manifest,
    sha256_file,
    verify_corpus,
)
from proviso.store import DocKind
from tests.helpers import make_simple_pdf


def test_manifest_save_and_load_roundtrip_and_find(tmp_path: Path) -> None:
    manifest_path = tmp_path / "data" / "corpus" / "manifest.yaml"
    doc = CorpusDocument(
        uin="SHAHLIP26045V042526",
        version="v4",
        insurer="Star Health",
        product_name="Arogya Sanjeevani Policy",
        doc_kind=DocKind.WORDING,
        file_name="star_arogya.pdf",
        source_url="https://www.starhealth.in/downloads/arogya.pdf",
        sha256="A" * 64,
        page_count=32,
        irdai_standard_product=True,
        notes="Post-2024 wording",
    )
    save_manifest(CorpusManifest(documents=(doc,)), manifest_path)

    loaded = load_manifest(manifest_path)
    assert len(loaded.documents) == 1
    assert loaded.documents[0].sha256 == "a" * 64
    assert loaded.find("SHAHLIP26045V042526", DocKind.WORDING).file_name == "star_arogya.pdf"

    with pytest.raises(NotFoundError):
        loaded.find("SHAHLIP26045V042526", DocKind.CIS)


def test_manifest_rejects_duplicate_uin_doc_kind_and_bad_yaml(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "dup.yaml"
    bad_yaml.write_text(
        """
documents:
  - uin: SHAHLIP26045V042526
    version: v4
    insurer: Star Health
    product_name: Arogya Sanjeevani
    doc_kind: wording
    file_name: a.pdf
    source_url: https://example.in/a.pdf
    sha256: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    page_count: 10
  - uin: SHAHLIP26045V042526
    version: v4
    insurer: Star Health
    product_name: Arogya Sanjeevani
    doc_kind: wording
    file_name: b.pdf
    source_url: https://example.in/b.pdf
    sha256: "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
    page_count: 12
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="Duplicate"):
        load_manifest(bad_yaml)

    empty_yaml = tmp_path / "empty.yaml"
    empty_yaml.write_text("", encoding="utf-8")
    with pytest.raises(ConfigError, match="empty"):
        load_manifest(empty_yaml)

    broken_yaml = tmp_path / "broken.yaml"
    broken_yaml.write_text("documents: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="parse YAML"):
        load_manifest(broken_yaml)

    with pytest.raises(ConfigError, match="not found"):
        load_manifest(tmp_path / "missing.yaml")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"file_name": "../escape.pdf"}, "plain filename"),
        ({"source_url": "ftp://example.in/policy.pdf"}, "http://"),
        ({"sha256": "not-a-hex-digest"}, "64 hexadecimal"),
        ({"uin": "   "}, "blank"),
    ],
)
def test_corpus_document_rejects_invalid_fields(
    kwargs: dict[str, object],
    match: str,
) -> None:
    base: dict[str, object] = {
        "uin": "SHAHLIP26045V042526",
        "version": "v4",
        "insurer": "Star Health",
        "product_name": "Arogya Sanjeevani",
        "doc_kind": DocKind.WORDING,
        "file_name": "arogya.pdf",
        "source_url": "https://example.in/arogya.pdf",
        "sha256": "a" * 64,
        "page_count": 5,
    }
    base.update(kwargs)
    with pytest.raises(ValueError, match=match):
        CorpusDocument.model_validate(base)


def test_corpus_add_idempotent_conflict_and_replace(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.yaml"
    raw_dir = tmp_path / "raw"
    downloads = tmp_path / "downloads"
    pdf_v1 = make_simple_pdf(
        downloads / "star_arogya.pdf",
        pages=3,
        label="Star v4",
        extra_lines=("UIN: SHAHLIP26045V042526",),
    )

    first = add_corpus_document(
        pdf_v1,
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
    assert first.status == "added"
    assert first.document.page_count == 3
    assert first.copied_to == raw_dir / "star_arogya.pdf"
    assert (raw_dir / "star_arogya.pdf").is_file()

    # Re-adding the same file from raw_dir is a clean no-op with no copy.
    second = add_corpus_document(
        raw_dir / "star_arogya.pdf",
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
    assert second.status == "unchanged"
    assert second.copied_to is None

    # A different PDF for the same (uin, doc_kind) fails unless replace=True.
    pdf_v2 = make_simple_pdf(
        downloads / "star_arogya_new.pdf",
        pages=4,
        label="Star updated",
        extra_lines=("UIN: SHAHLIP26045V042526",),
    )
    with pytest.raises(DataIntegrityError) as exc_info:
        add_corpus_document(
            pdf_v2,
            manifest_path=manifest_path,
            raw_dir=raw_dir,
            uin="SHAHLIP26045V042526",
            version="v4",
            insurer="Star Health",
            product_name="Arogya Sanjeevani Policy",
            doc_kind=DocKind.WORDING,
            source_url="https://www.starhealth.in/downloads/arogya.pdf",
        )
    assert exc_info.value.code == "data_integrity_error"

    replaced = add_corpus_document(
        pdf_v2,
        manifest_path=manifest_path,
        raw_dir=raw_dir,
        uin="SHAHLIP26045V042526",
        version="v4",
        insurer="Star Health",
        product_name="Arogya Sanjeevani Policy",
        doc_kind=DocKind.WORDING,
        source_url="https://www.starhealth.in/downloads/arogya.pdf",
        replace=True,
    )
    assert replaced.status == "replaced"
    assert replaced.document.page_count == 4
    assert replaced.document.sha256 == sha256_file(pdf_v2)


def test_corpus_add_uin_check_matching_mismatching_override_and_missing(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.yaml"
    raw_dir = tmp_path / "raw"
    downloads = tmp_path / "downloads"

    # 1. Matching UIN (even with internal spaces from PDF glyph spacing) succeeds.
    matching_pdf = make_simple_pdf(
        downloads / "nia_wording.pdf",
        pages=2,
        label="NIA Wording",
        extra_lines=("UIN: NIAHLIP 25040 V102425",),
    )
    assert extract_pdf_uins(matching_pdf) == ("NIAHLIP25040V102425",)
    added = add_corpus_document(
        matching_pdf,
        manifest_path=manifest_path,
        raw_dir=raw_dir,
        uin="NIAHLIP25040V102425",
        version="v10",
        insurer="The New India Assurance Co. Ltd.",
        product_name="New India Mediclaim Policy",
        doc_kind=DocKind.WORDING,
        source_url="https://www.newindia.co.in/wording.pdf",
    )
    assert added.status == "added"

    # 2. Mismatching UIN (e.g. older v08 CIS next to v10 wording) raises ConfigError
    #    and does NOT copy the wrong-version PDF into raw_dir.
    older_cis_pdf = make_simple_pdf(
        downloads / "nia_cis_old.pdf",
        pages=2,
        label="NIA CIS",
        extra_lines=("Customer Information Sheet | UIN: NIAHLIP25040V082425",),
    )
    with pytest.raises(
        ConfigError,
        match=r"PDF declares UIN\(s\) NIAHLIP25040V082425, not NIAHLIP25040V102425",
    ):
        add_corpus_document(
            older_cis_pdf,
            manifest_path=manifest_path,
            raw_dir=raw_dir,
            uin="NIAHLIP25040V102425",
            version="v10",
            insurer="The New India Assurance Co. Ltd.",
            product_name="New India Mediclaim Policy",
            doc_kind=DocKind.CIS,
            source_url="https://www.newindia.co.in/cis.pdf",
        )
    assert not (raw_dir / "nia_cis_old.pdf").exists()

    # 3. allow_uin_mismatch=True overrides the check intentionally.
    overridden = add_corpus_document(
        older_cis_pdf,
        manifest_path=manifest_path,
        raw_dir=raw_dir,
        uin="NIAHLIP25040V102425",
        version="v10",
        insurer="The New India Assurance Co. Ltd.",
        product_name="New India Mediclaim Policy",
        doc_kind=DocKind.CIS,
        source_url="https://www.newindia.co.in/cis.pdf",
        allow_uin_mismatch=True,
    )
    assert overridden.status == "added"

    # 4. Missing UIN (e.g. the new 5-page New India CIS mentioning UPLIFT) logs a
    #    warning and succeeds with --notes.
    no_uin_pdf = make_simple_pdf(
        downloads / "nia_cis_new.pdf",
        pages=1,
        label="Customer Information Sheet UPLIFT Plan",
    )
    assert extract_pdf_uins(no_uin_pdf) == ()
    with structlog.testing.capture_logs() as captured:
        no_uin_result = add_corpus_document(
            no_uin_pdf,
            manifest_path=manifest_path,
            raw_dir=raw_dir,
            uin="NIAHLIP25040V102425",
            version="v10",
            insurer="The New India Assurance Co. Ltd.",
            product_name="New India Mediclaim Policy",
            doc_kind=DocKind.RIDER,
            source_url="https://www.newindia.co.in/cis_new.pdf",
            notes="Latest CIS from newindia.co.in (prints no UIN; mentions UPLIFT plan)",
        )
    assert no_uin_result.status == "added"
    assert no_uin_result.document.notes is not None
    assert any(
        entry.get("event") == "corpus.add.uin_not_found" and entry.get("log_level") == "warning"
        for entry in captured
    )


def test_verify_corpus_detects_missing_hash_mismatch_page_mismatch_and_untracked(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.yaml"
    raw_dir = tmp_path / "raw"
    pdf_ok = make_simple_pdf(
        raw_dir / "ok.pdf",
        pages=2,
        label="OK",
        extra_lines=("UIN: SHAHLIP26045V042526",),
    )

    add_corpus_document(
        pdf_ok,
        manifest_path=manifest_path,
        raw_dir=raw_dir,
        uin="SHAHLIP26045V042526",
        version="v4",
        insurer="Star Health",
        product_name="Arogya Sanjeevani",
        doc_kind=DocKind.WORDING,
        source_url="https://example.in/ok.pdf",
    )

    clean_report = verify_corpus(manifest_path, raw_dir)
    assert clean_report.is_ok
    assert clean_report.items[0].status == "ok"

    # Untracked PDF in raw_dir fails verification.
    make_simple_pdf(raw_dir / "stray.pdf", pages=1, label="Stray")
    untracked_report = verify_corpus(manifest_path, raw_dir)
    assert not untracked_report.is_ok
    assert untracked_report.untracked_files == ("stray.pdf",)
    (raw_dir / "stray.pdf").unlink()

    # Overwriting ok.pdf with different content triggers sha256_mismatch.
    make_simple_pdf(raw_dir / "ok.pdf", pages=3, label="Tampered")
    tampered_report = verify_corpus(manifest_path, raw_dir)
    assert not tampered_report.is_ok
    assert tampered_report.items[0].status == "sha256_mismatch"

    # Matching hash but wrong expected page_count triggers page_count_mismatch.
    manifest = load_manifest(manifest_path)
    wrong_pages_doc = manifest.documents[0].model_copy(
        update={"sha256": sha256_file(raw_dir / "ok.pdf"), "page_count": 99}
    )
    save_manifest(CorpusManifest(documents=(wrong_pages_doc,)), manifest_path)
    page_report = verify_corpus(manifest_path, raw_dir)
    assert not page_report.is_ok
    assert page_report.items[0].status == "page_count_mismatch"

    # Deleting the file triggers missing.
    (raw_dir / "ok.pdf").unlink()
    missing_report = verify_corpus(manifest_path, raw_dir)
    assert not missing_report.is_ok
    assert missing_report.items[0].status == "missing"


def test_corrupt_pdf_raises_parse_error(tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt.pdf"
    corrupt.write_bytes(b"not a valid pdf header")
    with pytest.raises(ParseError) as exc_info:
        count_pdf_pages(corrupt)
    assert exc_info.value.code == "parse_error"
