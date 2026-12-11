"""Local-only golden tests against real insurer PDFs in ``data/raw/``.

Marked ``@pytest.mark.corpus`` and never run in CI. Skips cleanly whenever
``data/corpus/manifest.yaml`` or ``data/raw/`` lacks the corresponding PDF.
Every assertion searches parsed output rather than hard-coded coordinates.
"""

from pathlib import Path

import pytest

from proviso.config import get_settings
from proviso.errors import ConfigError, NotFoundError
from proviso.ingest import ParsedDocument, load_manifest, parse_pdf
from proviso.store import DocKind

pytestmark = pytest.mark.corpus

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _parse_corpus_pdf(uin: str, doc_kind: DocKind) -> ParsedDocument:
    settings = get_settings()
    manifest_path = _REPO_ROOT / settings.ingest.manifest_path
    raw_dir = _REPO_ROOT / settings.ingest.raw_dir
    if not manifest_path.is_file():
        pytest.skip(f"Corpus manifest not found at {manifest_path}")
    try:
        manifest = load_manifest(manifest_path)
        entry = manifest.find(uin, doc_kind)
    except (ConfigError, NotFoundError):
        pytest.skip(f"Manifest lacks ({uin}, {doc_kind.value})")

    pdf_path = raw_dir / entry.file_name
    if not pdf_path.is_file():
        pytest.skip(f"Real PDF not present locally: {pdf_path}")

    return parse_pdf(pdf_path, settings=settings.ingest, use_cache=True)


def _all_canonical_texts(doc: ParsedDocument) -> list[str]:
    texts = [block.text for block in doc.blocks]
    for table in doc.tables:
        texts.extend(cell.text for cell in table.cells)
    return texts


def test_new_india_wording_golden_strings_and_ocr_region() -> None:
    doc = _parse_corpus_pdf("NIAHLIP25040V102425", DocKind.WORDING)
    texts = _all_canonical_texts(doc)
    joined = "\n".join(texts)

    # Justified wide-gap spacing (pdfium get_text_bounded glues these to Thisis / AYUSHMedical).
    assert "This is Your" in joined
    assert "AYUSH Medical" in joined
    # Soft hyphen across line break keeps the hyphen without space.
    assert "pre-authorization" in joined
    # Symbol PUA bullet U+F0B7 mapped to Unicode bullet U+2022.
    assert any(
        "\u2022" in text and ("BASIC Plan" in text or "UPLIFT Plan" in text) for text in texts
    )
    # Zero-char logo/banner region falls back cleanly to OCR with text_source="ocr".
    ocr_blocks = [b for b in doc.blocks if b.text_source == "ocr"]
    assert len(ocr_blocks) >= 1
    # Zero leftover BEL or STX control chars in canonical output.
    assert "\x07" not in joined
    assert "\x02" not in joined


def test_star_wording_golden_strings_matrix_scale_tracked_overlap_and_bel() -> None:
    doc = _parse_corpus_pdf("SHAHLIP26045V042526", DocKind.WORDING)
    texts = _all_canonical_texts(doc)
    joined = "\n".join(texts)

    # Font size 1.0 with scaled text matrix: no false spaces ("fl oor" / "fi xed").
    assert "fixed" in joined.lower()
    assert "floor" in joined.lower()
    assert "fi xed" not in joined.lower()
    assert "fl oor" not in joined.lower()

    # Tracked heading stays joined as words, not split into letters.
    assert "LIST OF INSURANCE OMBUDSMAN" in joined

    # Star p2 duplicated header does not interleave when overlap guard fires.
    p2_texts = "\n".join(b.text for b in doc.blocks if b.page == 2)
    assert "ANSDT" not in p2_texts

    # Star's 211+ BEL (\x07) list separators are completely stripped into clean spaces.
    assert "\x07" not in joined
    assert any("Having qualified" in text for text in texts)
