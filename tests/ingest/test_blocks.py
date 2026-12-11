"""Unit tests for the M1.2a IR and ``from_docling`` (marker, multi-page spans, TableCell, widening)."""

import json

from docling_core.types.doc.base import BoundingBox, CoordOrigin, Size
from docling_core.types.doc.common.content_layer import ContentLayer
from docling_core.types.doc.common.reference import ProvenanceItem
from docling_core.types.doc.document import DoclingDocument
from docling_core.types.doc.items.group import ListGroup
from docling_core.types.doc.items.table.table_data import TableCell as DoclingTableCell
from docling_core.types.doc.items.table.table_data import TableData
from docling_core.types.doc.labels import DocItemLabel

from proviso.ingest import (
    BlockLabel,
    FurnitureReport,
    Glyph,
    PagePreflight,
    ParsedDocument,
    PreflightReport,
    QualityReport,
    StageTimings,
    compute_quality_report,
    from_docling,
)


def _glyphs_at(
    text: str,
    *,
    start_x: float,
    y: float,
    em: float = 11.0,
    advance: float = 6.0,
    start_index: int = 0,
    font_weight: int = 400,
    font_name: str = "Calibri",
) -> list[Glyph]:
    glyphs: list[Glyph] = []
    x = start_x
    for offset, ch in enumerate(text):
        glyphs.append(
            Glyph(
                index=start_index + offset,
                codepoint=ord(ch),
                generated=False,
                map_error=False,
                tight_left=x + 0.5,
                tight_bottom=y,
                tight_right=x + advance - 0.5,
                tight_top=y + em * 0.8,
                loose_left=x,
                loose_bottom=y - 1.0,
                loose_right=x + advance,
                loose_top=y + em,
                origin_x=x,
                origin_y=y,
                em=em,
                font_weight=font_weight,
                font_name=font_name,
            )
        )
        x += advance
    return glyphs


def _build_handcrafted_docling_doc() -> tuple[DoclingDocument, dict[int, tuple[Glyph, ...]]]:
    doc = DoclingDocument(name="synthetic_policy")
    doc.add_page(page_no=1, size=Size(width=595.0, height=842.0))
    doc.add_page(page_no=2, size=Size(width=595.0, height=842.0))

    p1_glyphs: list[Glyph] = []
    p2_glyphs: list[Glyph] = []

    # Page 1 header (FURNITURE)
    header_prov = ProvenanceItem(
        page_no=1,
        bbox=BoundingBox(l=40.0, t=830.0, r=550.0, b=810.0, coord_origin=CoordOrigin.BOTTOMLEFT),
        charspan=(0, 12),
    )
    doc.add_text(
        label=DocItemLabel.PAGE_HEADER,
        text="Test Insurer",
        prov=header_prov,
        content_layer=ContentLayer.FURNITURE,
    )
    p1_glyphs.extend(_glyphs_at("Test Insurer", start_x=45.0, y=814.0, em=9.0))

    # Section heading (bold 14pt; Block must NOT have a `level` attribute)
    heading_prov = ProvenanceItem(
        page_no=1,
        bbox=BoundingBox(l=54.0, t=765.0, r=400.0, b=740.0, coord_origin=CoordOrigin.BOTTOMLEFT),
        charspan=(0, 11),
    )
    doc.add_heading(text="4. Coverage", prov=heading_prov)
    p1_glyphs.extend(
        _glyphs_at(
            "4. Coverage",
            start_x=56.0,
            y=745.0,
            em=14.0,
            start_index=len(p1_glyphs),
            font_weight=700,
            font_name="Calibri,Bold",
        )
    )

    # Multi-page paragraph (spans page 1 -> page 2) with curly quote in PDF vs straight in Docling
    body_prov_p1 = ProvenanceItem(
        page_no=1,
        bbox=BoundingBox(l=54.0, t=720.0, r=540.0, b=695.0, coord_origin=CoordOrigin.BOTTOMLEFT),
        charspan=(0, 26),
    )
    body_prov_p2 = ProvenanceItem(
        page_no=2,
        bbox=BoundingBox(l=54.0, t=780.0, r=540.0, b=755.0, coord_origin=CoordOrigin.BOTTOMLEFT),
        charspan=(27, 47),
    )
    body_item = doc.add_text(
        label=DocItemLabel.TEXT,
        text="Insured's care continues on page two.",
        prov=body_prov_p1,
    )
    body_item.prov.append(body_prov_p2)
    p1_glyphs.extend(
        _glyphs_at("Insured\u2019s care", start_x=56.0, y=700.0, start_index=len(p1_glyphs))
    )
    p2_glyphs.extend(
        _glyphs_at("continues on page two.", start_x=56.0, y=760.0, start_index=len(p2_glyphs))
    )

    # ListItem with explicit marker ("4.4.10") inside a ListGroup (no DeprecationWarning)
    list_group: ListGroup = doc.add_list_group()
    list_prov = ProvenanceItem(
        page_no=1,
        bbox=BoundingBox(l=70.0, t=670.0, r=540.0, b=645.0, coord_origin=CoordOrigin.BOTTOMLEFT),
        charspan=(0, 22),
    )
    doc.add_list_item(
        text="Room rent cover",
        enumerated=True,
        marker="4.4.10",
        orig="4.4.10 Room rent cover",
        parent=list_group,
        prov=list_prov,
    )
    p1_glyphs.extend(
        _glyphs_at("4.4.10 Room rent cover", start_x=72.0, y=650.0, start_index=len(p1_glyphs))
    )

    # Table with a spanning header (col_span=2) and a cell whose box is slightly tighter than its text
    cell_hdr_bbox = BoundingBox(
        l=54.0, t=600.0, r=300.0, b=575.0, coord_origin=CoordOrigin.BOTTOMLEFT
    )
    cell_r1c0_bbox = BoundingBox(
        l=54.0, t=575.0, r=170.0, b=550.0, coord_origin=CoordOrigin.BOTTOMLEFT
    )
    # Intentionally tight on the right (r=228.5 vs last '0' centre at 230.25 > 228.5+1.0 -> widening recovers '0')
    cell_r1c1_tight_bbox = BoundingBox(
        l=190.0, t=575.0, r=228.5, b=550.0, coord_origin=CoordOrigin.BOTTOMLEFT
    )
    # Cell where PDF only has "Cap" while Docling says "Cap Extra" -> short_vs_docling=True, PDF kept
    cell_r2c0_bbox = BoundingBox(
        l=54.0, t=550.0, r=170.0, b=525.0, coord_origin=CoordOrigin.BOTTOMLEFT
    )
    cell_r2c1_bbox = BoundingBox(
        l=190.0, t=550.0, r=300.0, b=525.0, coord_origin=CoordOrigin.BOTTOMLEFT
    )

    table_data = TableData(
        num_rows=3,
        num_cols=2,
        table_cells=[
            DoclingTableCell(
                text="Schedule of Limits",
                start_row_offset_idx=0,
                end_row_offset_idx=1,
                start_col_offset_idx=0,
                end_col_offset_idx=2,
                column_header=True,
                bbox=cell_hdr_bbox,
            ),
            DoclingTableCell(
                text="Room Rent",
                start_row_offset_idx=1,
                end_row_offset_idx=2,
                start_col_offset_idx=0,
                end_col_offset_idx=1,
                row_header=True,
                bbox=cell_r1c0_bbox,
            ),
            DoclingTableCell(
                text="Rs. 5000",
                start_row_offset_idx=1,
                end_row_offset_idx=2,
                start_col_offset_idx=1,
                end_col_offset_idx=2,
                bbox=cell_r1c1_tight_bbox,
            ),
            DoclingTableCell(
                text="Cap Extra",
                start_row_offset_idx=2,
                end_row_offset_idx=3,
                start_col_offset_idx=0,
                end_col_offset_idx=1,
                bbox=cell_r2c0_bbox,
            ),
            DoclingTableCell(
                text="At Actuals",
                start_row_offset_idx=2,
                end_row_offset_idx=3,
                start_col_offset_idx=1,
                end_col_offset_idx=2,
                bbox=cell_r2c1_bbox,
            ),
        ],
    )
    table_prov = ProvenanceItem(
        page_no=1,
        bbox=BoundingBox(l=54.0, t=600.0, r=310.0, b=520.0, coord_origin=CoordOrigin.BOTTOMLEFT),
        charspan=(0, 0),
    )
    doc.add_table(data=table_data, prov=table_prov)

    p1_glyphs.extend(
        _glyphs_at("Schedule of Limits", start_x=58.0, y=580.0, start_index=len(p1_glyphs))
    )
    p1_glyphs.extend(_glyphs_at("Room Rent", start_x=58.0, y=555.0, start_index=len(p1_glyphs)))
    # 8 chars * 5pt = 40pt from 192..232 -> last char centre at 229.5 + shift -> needs widening
    p1_glyphs.extend(
        _glyphs_at("Rs. 5000", start_x=192.0, y=555.0, advance=5.1, start_index=len(p1_glyphs))
    )
    p1_glyphs.extend(_glyphs_at("Cap", start_x=58.0, y=530.0, start_index=len(p1_glyphs)))
    p1_glyphs.extend(_glyphs_at("At Actuals", start_x=192.0, y=530.0, start_index=len(p1_glyphs)))

    return doc, {1: tuple(p1_glyphs), 2: tuple(p2_glyphs)}


def test_from_docling_captures_marker_multipage_spans_typography_tables_and_widening() -> None:
    doc, page_glyphs = _build_handcrafted_docling_doc()
    snapshots = {
        "layout": "docling-project/docling-layout-heron@8f39ad3c0b4c",
        "tableformer": "docling-project/docling-models@abcdef123456",
    }
    parsed = from_docling(
        doc,
        sha256="c" * 64,
        page_glyphs_by_page=page_glyphs,
        device="cpu",
        docling_version="2.158.0",
        model_snapshots=snapshots,
    )

    assert parsed.page_count == 2
    assert parsed.model_snapshots == snapshots
    heading = next(b for b in parsed.blocks if b.label == BlockLabel.HEADING)
    assert not hasattr(heading, "level")
    assert heading.text == "4. Coverage"
    assert heading.font_size == 14.0
    assert heading.is_bold is True

    # Multi-page block preserves both spans and keeps PDF curly quote verbatim.
    body = next(b for b in parsed.blocks if b.label == BlockLabel.TEXT)
    assert [s.page for s in body.spans] == [1, 2]
    assert body.text == "Insured\u2019s care continues on page two."
    assert body.docling_text == "Insured's care continues on page two."
    assert body.text_source == "pdf"
    assert body.agrees_with_docling is True

    # ListItem preserves marker ("4.4.10") and canonical text from PDF.
    list_item = next(b for b in parsed.blocks if b.label == BlockLabel.LIST_ITEM)
    assert list_item.marker == "4.4.10"
    assert list_item.text == "4.4.10 Room rent cover"

    # TableBlock stores TableCells (no flattened `rows`), non-duplicating `grid()`,
    # widens tight cell bbox, and flags `short_vs_docling` while keeping PDF text.
    assert len(parsed.tables) == 1
    table = parsed.tables[0]
    assert not hasattr(table, "rows")
    assert table.n_rows == 3
    assert table.n_cols == 2

    grid = table.grid()
    assert grid[0] == ("Schedule of Limits", None)  # spanned cell NOT duplicated
    assert grid[1] == ("Room Rent", "Rs. 5000")  # widened cell recovered final '0'
    assert grid[2] == ("Cap", "At Actuals")  # PDF text kept even when shorter

    widened_cell = next(c for c in table.cells if c.row == 1 and c.col == 1)
    assert widened_cell.bbox is not None
    assert widened_cell.bbox.right > 228.5
    assert widened_cell.short_vs_docling is False

    short_cell = next(c for c in table.cells if c.row == 2 and c.col == 0)
    assert short_cell.text == "Cap"
    assert short_cell.docling_text == "Cap Extra"
    assert short_cell.text_source == "pdf"
    assert short_cell.short_vs_docling is True

    # JSON round-trip via ParsedDocument.from_dict.
    reloaded = ParsedDocument.from_dict(json.loads(parsed.to_json()))
    assert reloaded == parsed


def test_from_docling_assigns_overlapping_cell_glyph_once_to_smaller_box() -> None:
    doc = DoclingDocument(name="overlapping_cells")
    doc.add_page(page_no=1, size=Size(width=595.0, height=842.0))

    # Larger outer cell (180x80) and smaller overlapping inner cell (70x30).
    large_bbox = BoundingBox(
        l=50.0,
        t=600.0,
        r=230.0,
        b=520.0,
        coord_origin=CoordOrigin.BOTTOMLEFT,
    )
    small_bbox = BoundingBox(
        l=120.0,
        t=585.0,
        r=190.0,
        b=555.0,
        coord_origin=CoordOrigin.BOTTOMLEFT,
    )
    table_data = TableData(
        num_rows=1,
        num_cols=2,
        table_cells=[
            DoclingTableCell(
                text="Outer Inner",
                start_row_offset_idx=0,
                end_row_offset_idx=1,
                start_col_offset_idx=0,
                end_col_offset_idx=1,
                bbox=large_bbox,
            ),
            DoclingTableCell(
                text="Inner",
                start_row_offset_idx=0,
                end_row_offset_idx=1,
                start_col_offset_idx=1,
                end_col_offset_idx=2,
                bbox=small_bbox,
            ),
        ],
    )
    table_prov = ProvenanceItem(
        page_no=1,
        bbox=large_bbox,
        charspan=(0, 0),
    )
    doc.add_table(data=table_data, prov=table_prov)

    # "Outer" sits only in the large box; "Inner" sits in the overlap of both boxes.
    outer_glyphs = _glyphs_at("Outer", start_x=60.0, y=565.0, start_index=0)
    inner_glyphs = _glyphs_at("Inner", start_x=130.0, y=565.0, start_index=len(outer_glyphs))
    page_glyphs = {1: (*outer_glyphs, *inner_glyphs)}

    parsed = from_docling(
        doc,
        sha256="e" * 64,
        page_glyphs_by_page=page_glyphs,
        model_snapshots={"layout": "docling-project/docling-layout-heron@8f39ad3c0b4c"},
    )
    assert len(parsed.tables) == 1
    large_cell = next(c for c in parsed.tables[0].cells if c.col == 0)
    small_cell = next(c for c in parsed.tables[0].cells if c.col == 1)

    # Overlapping "Inner" glyphs are assigned once, exclusively to the smaller box.
    assert small_cell.text == "Inner"
    assert large_cell.text == "Outer"
    assert "Inner" not in large_cell.text

    # QualityReport records the 5 overlapping visible glyphs in multi_claimed_chars
    # while insertion_rate stays 0.0 because nothing was duplicated.
    preflight = PreflightReport(
        pages=(
            PagePreflight(
                page=1,
                n_chars=10,
                n_non_ws_chars=10,
                n_map_errors=0,
                n_control=0,
                n_private_use=0,
                wordlike_share=1.0,
                textless=False,
                garbled=False,
            ),
        ),
        textless_pages=(),
        garbled_pages=(),
    )
    quality = compute_quality_report(
        parsed,
        page_glyphs_by_page=page_glyphs,
        preflight=preflight,
        furniture_report=FurnitureReport(removed_total=0, by_reason={}, samples=()),
        timings=StageTimings(0.01, 0.01, 0.01, 0.01, 0.04),
    )
    assert quality.multi_claimed_chars == 5
    assert quality.pages[0].multi_claimed_chars == 5
    assert quality.insertion_rate == 0.0
    assert quality.model_snapshots == parsed.model_snapshots
    assert QualityReport.from_dict(quality.to_dict()) == quality


def test_from_docling_routes_textless_and_garbled_pages_to_ocr() -> None:
    doc, page_glyphs = _build_handcrafted_docling_doc()
    parsed = from_docling(
        doc,
        sha256="d" * 64,
        page_glyphs_by_page=page_glyphs,
        garbled_pages=(1,),
    )
    heading = next(b for b in parsed.blocks if b.label == BlockLabel.HEADING)
    assert heading.text_source == "ocr"
    assert heading.text == "4. Coverage"
    for cell in parsed.tables[0].cells:
        assert cell.text_source == "ocr"
        assert cell.text == cell.docling_text
