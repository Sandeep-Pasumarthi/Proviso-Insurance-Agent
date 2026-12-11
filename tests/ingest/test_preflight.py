"""Unit tests for per-page PDF preflight (textless and garbled page detection)."""

from pathlib import Path

from proviso.ingest import Glyph, clear_glyph_cache, preflight_page_glyphs, preflight_pdf
from tests.helpers import make_simple_pdf


def _glyphs_from_string(
    text: str,
    *,
    map_error_indices: frozenset[int] = frozenset(),
) -> list[Glyph]:
    glyphs: list[Glyph] = []
    x = 50.0
    for idx, ch in enumerate(text):
        glyphs.append(
            Glyph(
                index=idx,
                codepoint=ord(ch),
                generated=False,
                map_error=idx in map_error_indices,
                tight_left=x,
                tight_bottom=700.0,
                tight_right=x + 5.0,
                tight_top=710.0,
                loose_left=x,
                loose_bottom=699.0,
                loose_right=x + 6.0,
                loose_top=712.0,
                origin_x=x,
                origin_y=700.0,
                em=11.0,
            )
        )
        x += 6.0
    return glyphs


def test_preflight_clean_digital_page_passes_with_mapped_bullets() -> None:
    sample = (
        "\uf0b7 Coverage for Inpatient Hospitalisation includes room rent, nursing expenses, "
        "surgeon fees, and intensive care unit charges subject to policy terms."
    )
    stats = preflight_page_glyphs(1, _glyphs_from_string(sample))
    assert stats.textless is False
    assert stats.garbled is False
    assert stats.n_private_use == 0  # mapped U+F0B7 bullet is excluded from unmapped PUA
    assert stats.n_control == 0
    assert stats.n_map_errors == 0
    assert stats.wordlike_share is not None
    assert stats.wordlike_share >= 0.90


def test_preflight_detects_textless_page() -> None:
    stats = preflight_page_glyphs(2, _glyphs_from_string("Page 2"))
    assert stats.textless is True
    assert stats.garbled is False


def test_preflight_detects_garbled_by_map_errors_ctrl_pua_and_low_wordlike() -> None:
    # 1. > 2% Unicode map errors.
    clean_text = "This policy covers inpatient hospitalisation and day care treatment expenses."
    bad_map = preflight_page_glyphs(
        1,
        _glyphs_from_string(clean_text, map_error_indices=frozenset({0, 1, 2, 3, 4})),
    )
    assert bad_map.garbled is True
    assert "map_errors" in bad_map.garble_reasons

    # 2. > 0.5 per mille unmapped PUA / control chars.
    bad_pua = preflight_page_glyphs(1, _glyphs_from_string(f"{clean_text}\ue010"))
    assert bad_pua.garbled is True
    assert "ctrl_pua" in bad_pua.garble_reasons

    # 3. < 60% word-like alphabetic tokens (broken CMap gibberish).
    gibberish = "xqzt prmn kldf bcdf ghjk mnpq rstv wxyz fghj klmn zxcv bnmq"
    bad_words = preflight_page_glyphs(1, _glyphs_from_string(gibberish))
    assert bad_words.garbled is True
    assert "low_wordlike" in bad_words.garble_reasons


def test_preflight_pdf_flags_blank_reportlab_page(tmp_path: Path) -> None:
    clear_glyph_cache()
    pdf_path = make_simple_pdf(
        tmp_path / "with_blank.pdf",
        pages=3,
        label="Preflight Test",
        blank_pages=(2,),
    )
    report = preflight_pdf(pdf_path)
    assert len(report.pages) == 3
    assert report.textless_pages == (2,)
    assert report.garbled_pages == ()
    assert report.ocr_fallback_pages == frozenset({2})
