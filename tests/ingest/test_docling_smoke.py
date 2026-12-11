"""End-to-end Docling smoke test on a ReportLab-generated 3-page synthetic policy."""

from pathlib import Path

import pytest

from proviso.config import IngestDevice, IngestSettings
from proviso.ingest import BlockLabel, parse_pdf
from tests.helpers import make_synthetic_policy_pdf

pytestmark = pytest.mark.docling


def test_docling_end_to_end_parses_synthetic_policy_captures_markers_tables_and_quality(
    tmp_path: Path,
) -> None:
    pdf_path = make_synthetic_policy_pdf(tmp_path / "synthetic_policy.pdf")
    settings = IngestSettings(
        cache_dir=tmp_path / "docling_cache",
        device=IngestDevice.AUTO,
        ocr="off",
        table_mode="fast",
    )

    parsed = parse_pdf(pdf_path, settings=settings, use_cache=True)
    assert parsed.page_count == 3
    assert parsed.cache_hit is False
    assert parsed.docling_cache_hit is False
    assert parsed.model_snapshots
    assert parsed.textless_pages == ()
    assert parsed.garbled_pages == ()
    assert len(parsed.blocks) > 0
    assert len(parsed.tables) >= 1

    # Every block has valid multi-span geometry and canonical text.
    for block in parsed.blocks:
        assert len(block.spans) >= 1
        assert 1 <= block.page <= 3
        assert block.bbox.right >= block.bbox.left
        assert block.bbox.bottom >= block.bbox.top

    assert parsed.quality is not None
    assert parsed.quality.model_snapshots == parsed.model_snapshots
    assert parsed.quality.furniture_removed_total >= 3
    assert parsed.quality.non_furniture_coverage is not None
    assert parsed.quality.non_furniture_coverage >= 0.95
    assert parsed.quality.insertion_rate <= 0.01

    joined_text = "\n".join(b.text for b in parsed.blocks)
    # Repeating header/UIN and Page x of 3 footer were stripped generically.
    assert "TESTHLIP00000V000000" not in joined_text
    assert "Page 1 of 3" not in joined_text
    assert "Page 2 of 3" not in joined_text
    # Line-end hyphen joined cleanly without space inside the paragraph block.
    auth_matches = [
        (idx, block)
        for idx, block in enumerate(parsed.blocks)
        if "authorization in a Network Hospital" in block.text
    ]
    assert len(auth_matches) == 1
    auth_idx, auth_block = auth_matches[0]
    if "pre-authorization" not in auth_block.text:
        # Docling segmented the two lines into separate blocks; joining across
        # blocks is 06b stitching, not M1.2a.
        assert auth_idx > 0
        assert parsed.blocks[auth_idx - 1].text.rstrip().endswith("pre-")
        assert auth_block.text.lstrip().startswith("authorization")
    assert "Note:" in joined_text

    # Numbered list items capture ListItem.marker.
    list_markers = [
        b.marker for b in parsed.blocks if b.label == BlockLabel.LIST_ITEM and b.marker is not None
    ]
    assert len(list_markers) >= 1

    # Structured TableCells and non-duplicating grid() capture Room Rent / Rs. 5,000/-.
    all_cell_texts = [cell.text for tbl in parsed.tables for cell in tbl.cells]
    assert any("Room Rent" in text for text in all_cell_texts)
    assert any("5,000" in text for text in all_cell_texts)
    assert len(parsed.tables[0].grid()) == parsed.tables[0].n_rows

    # Re-parsing hits Layer 2 cache without re-running Docling.
    cached = parse_pdf(pdf_path, settings=settings, use_cache=True)
    assert cached.cache_hit is True
    assert cached.docling_cache_hit is True
    assert cached.model_snapshots == parsed.model_snapshots
    assert cached.page_count == 3
