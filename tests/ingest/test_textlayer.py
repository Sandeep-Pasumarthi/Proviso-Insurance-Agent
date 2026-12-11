"""Pure unit, Hypothesis property, and ReportLab integration tests for B* textlayer."""

import re
from collections import Counter
from pathlib import Path

from hypothesis import given
from hypothesis import strategies as st

from proviso.ingest import (
    BBox,
    Glyph,
    PageGlyphReader,
    agrees_with_docling,
    assemble_region_text,
    clear_glyph_cache,
)
from proviso.ingest.textlayer import map_glyph_char
from tests.helpers import (
    make_matrix_scaled_pdf,
    make_tracked_heading_pdf,
    make_two_column_justified_pdf,
)

_FULL_PAGE_BL = BBox(
    left=0.0,
    top=842.0,
    right=595.0,
    bottom=0.0,
    page_width=595.0,
    page_height=842.0,
)


def _make_line_glyphs(
    chars: str,
    *,
    start_x: float = 50.0,
    y: float = 700.0,
    em: float = 12.0,
    advance: float = 6.0,
    extra_gap: float = 0.0,
    word_gap: float = 4.0,
    emit_space_glyph: bool = False,
    start_index: int = 0,
    font_weight: int | None = 400,
    font_name: str | None = "Calibri",
) -> list[Glyph]:
    """Build synthetic bottom-left ``Glyph`` records along a single baseline."""
    glyphs: list[Glyph] = []
    x = start_x
    idx = start_index
    for ch in chars:
        if ch == " " and not emit_space_glyph:
            x += word_gap
            continue
        glyphs.append(
            Glyph(
                index=idx,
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
        idx += 1
        x += advance + extra_gap
    return glyphs


def test_bstar_justified_wide_gaps_inserts_spaces() -> None:
    glyphs = _make_line_glyphs(
        "This is Your",
        em=12.0,
        advance=6.0,
        word_gap=3.6,  # 0.30 em gap with no real U+0020 glyph (New India p1)
    )
    res = assemble_region_text(glyphs, _FULL_PAGE_BL)
    assert res.text == "This is Your"
    assert res.text_source == "pdf"
    assert res.overlap_guard_fired is False
    assert res.font_size == 12.0
    assert res.is_bold is False


def test_bstar_effective_em_for_font_size_one_with_scaled_matrix() -> None:
    # Effective em = 1.0 * 12 = 12.0; slight inter-letter kerning 0.4 pt (0.033 em) must NOT split.
    glyphs = _make_line_glyphs("fixed floor", em=12.0, advance=6.0, extra_gap=0.4, word_gap=3.5)
    res = assemble_region_text(glyphs, _FULL_PAGE_BL)
    assert res.text == "fixed floor"
    assert res.font_size == 12.0


def test_bstar_tracked_heading_does_not_split_into_letters() -> None:
    # Uniform letter-spacing of 3.0 pt (0.25 em) + word gap of 7.8 pt (0.65 em).
    # Subtracting line median (0.25 em) leaves 0.00 em between letters and 0.40 em between words.
    glyphs = _make_line_glyphs(
        "POLICY WORDINGS",
        em=12.0,
        advance=7.0,
        extra_gap=3.0,
        word_gap=7.8,
        font_weight=700,
        font_name="Helvetica-Bold",
    )
    res = assemble_region_text(glyphs, _FULL_PAGE_BL)
    assert res.text == "POLICY WORDINGS"
    assert res.is_bold is True


def test_bstar_overlap_guard_rebuilds_duplicated_header_in_stream_order() -> None:
    copy1 = _make_line_glyphs("AROGYA", start_x=60.0, y=780.0, em=12.0, advance=8.0, start_index=0)
    copy2 = _make_line_glyphs(
        "AROGYA",
        start_x=60.5,
        y=780.2,
        em=12.0,
        advance=8.0,
        start_index=len(copy1),
    )
    res = assemble_region_text([*copy1, *copy2], _FULL_PAGE_BL)
    assert res.overlap_guard_fired is True
    assert res.text == "AROGYA AROGYA"


def test_bstar_soft_hyphens_at_line_end_join_without_space() -> None:
    for hyphen_ch in ("\ufffe", "\x02", "\u00ad"):
        line1 = _make_line_glyphs(
            f"pre{hyphen_ch}",
            start_x=54.0,
            y=700.0,
            em=11.0,
            start_index=0,
        )
        line2 = _make_line_glyphs(
            "authorization",
            start_x=54.0,
            y=684.0,
            em=11.0,
            start_index=len(line1),
        )
        res = assemble_region_text([*line1, *line2], _FULL_PAGE_BL)
        assert res.text == "pre-authorization"
        assert res.n_control == 0


def test_bstar_bel_control_char_separates_list_item_and_is_counted() -> None:
    glyphs = _make_line_glyphs(
        "i.\x07Having",
        start_x=54.0,
        y=700.0,
        em=11.0,
        emit_space_glyph=True,
    )
    res = assemble_region_text(glyphs, _FULL_PAGE_BL)
    assert res.text == "i. Having"
    assert "\x07" not in res.text
    assert res.n_control == 1


def test_bstar_pua_bullet_mapped_and_unknown_pua_counted() -> None:
    bullet_glyphs = _make_line_glyphs(
        "\uf0b7 BASIC Plan",
        start_x=54.0,
        y=700.0,
        em=11.0,
        emit_space_glyph=True,
    )
    res_bullet = assemble_region_text(bullet_glyphs, _FULL_PAGE_BL)
    assert res_bullet.text == "\u2022 BASIC Plan"
    assert res_bullet.n_private_use == 0

    unknown_pua = _make_line_glyphs("A\ue001B", start_x=54.0, y=700.0, em=11.0)
    res_pua = assemble_region_text(unknown_pua, _FULL_PAGE_BL)
    assert res_pua.text == "A\ue001B"
    assert res_pua.n_private_use == 1


def test_bstar_superscript_stays_on_same_line_without_splitting() -> None:
    base = _make_line_glyphs("30", start_x=54.0, y=700.0, em=10.0, advance=6.0, start_index=0)
    sup = _make_line_glyphs("th", start_x=66.0, y=704.0, em=6.0, advance=4.0, start_index=2)
    res = assemble_region_text([*base, *sup], _FULL_PAGE_BL)
    assert res.text == "30th"


def test_bstar_empty_region_falls_back_to_ocr_and_keeps_curly_quotes_verbatim() -> None:
    ocr_res = assemble_region_text([], _FULL_PAGE_BL, fallback_text="THE NEW INDIA ASSURANCE")
    assert ocr_res.text == "THE NEW INDIA ASSURANCE"
    assert ocr_res.text_source == "ocr"
    assert ocr_res.n_chars == 0

    curly = _make_line_glyphs("Insured\u2019s \u201cClaim\u201d", emit_space_glyph=True)
    pdf_res = assemble_region_text(curly, _FULL_PAGE_BL)
    assert pdf_res.text == "Insured\u2019s \u201cClaim\u201d"
    assert agrees_with_docling(pdf_res.text, 'Insured\'s "Claim"') is True
    # Diagnostic comparison ignores whitespace, Cc chars, quote/dash variants, and PUA bullets.
    assert agrees_with_docling("i. Having qualified", "i. \x07Having qualified") is True
    assert agrees_with_docling("POLICY WORDINGS", "POL ICY WORD INGS") is True
    assert agrees_with_docling("Co\u2013payment", "Co- payment") is True
    assert agrees_with_docling("\u2022 BASIC Plan", "\uf0b7 BASIC Plan") is True
    assert agrees_with_docling("Room Rent", "ICU Charges") is False


@given(
    lines=st.lists(
        st.text(
            alphabet=st.characters(
                min_codepoint=0x20,
                max_codepoint=0x024F,
                blacklist_categories=("Cs",),
            )
            | st.sampled_from(["\x07", "\x02", "\ufffe", "\u00ad", "\uf0b7", "\u2019", "\ufb01"]),
            min_size=1,
            max_size=24,
        ),
        min_size=1,
        max_size=4,
    )
)
def test_bstar_property_whitespace_free_output_equals_mapped_char_stream(
    lines: list[str],
) -> None:
    glyphs: list[Glyph] = []
    idx = 0
    y = 750.0
    for line in lines:
        line_glyphs = _make_line_glyphs(
            line,
            start_x=50.0,
            y=y,
            em=10.0,
            advance=6.0,
            emit_space_glyph=True,
            start_index=idx,
        )
        glyphs.extend(line_glyphs)
        idx += len(line_glyphs)
        y -= 20.0

    expected_chars = [mapped for g in glyphs if (mapped := map_glyph_char(g.codepoint)) is not None]
    res = assemble_region_text(glyphs, _FULL_PAGE_BL)
    if not expected_chars:
        assert res.text_source == "ocr"
        assert res.text == ""
    else:
        assert res.text_source == "pdf"
        compact = re.sub(r"\s+", "", res.text)
        assert compact == "".join(expected_chars)
        assert Counter(compact) == Counter(expected_chars)


def test_textlayer_reportlab_integration_matrix_tracked_and_two_column(tmp_path: Path) -> None:
    clear_glyph_cache()

    # 1. Font size 1.0 with 12x canvas.transform matrix.
    matrix_pdf = make_matrix_scaled_pdf(tmp_path / "matrix.pdf")
    with PageGlyphReader(matrix_pdf, sha256="1" * 64) as reader:
        glyphs = reader.get_page(0)
    res_mat = assemble_region_text(glyphs, _FULL_PAGE_BL)
    assert res_mat.text == "fixed floor specified"
    assert res_mat.font_size is not None
    assert 11.0 <= res_mat.font_size <= 13.0

    # 2. Tracked heading using charSpace.
    tracked_pdf = make_tracked_heading_pdf(tmp_path / "tracked.pdf")
    with PageGlyphReader(tracked_pdf, sha256="2" * 64) as reader:
        glyphs_t = reader.get_page(0)
    res_track = assemble_region_text(glyphs_t, _FULL_PAGE_BL)
    assert res_track.text == "POLICY WORDINGS"
    assert res_track.is_bold is True

    # 3. Two-column justified paragraph selected by column bbox.
    cols_pdf = make_two_column_justified_pdf(tmp_path / "two_col.pdf")
    with PageGlyphReader(cols_pdf, sha256="3" * 64) as reader:
        glyphs_c = reader.get_page(0)
    left_box = BBox(
        left=40.0,
        top=760.0,
        right=290.0,
        bottom=680.0,
        page_width=595.0,
        page_height=842.0,
    )
    right_box = BBox(
        left=305.0,
        top=760.0,
        right=560.0,
        bottom=680.0,
        page_width=595.0,
        page_height=842.0,
    )
    res_left = assemble_region_text(glyphs_c, left_box)
    res_right = assemble_region_text(glyphs_c, right_box)
    assert "This is Your policy wording" in res_left.text
    assert "AYUSH" not in res_left.text
    assert "AYUSH Medical cover applies" in res_right.text
    assert "This is Your" not in res_right.text
