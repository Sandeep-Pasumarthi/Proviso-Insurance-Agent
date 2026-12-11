"""PDF-native canonical text extraction using the B* character-gap algorithm.

Docling supplies layout regions and reading order; this module supplies the
verbatim canonical words directly from the PDF text layer via ``pypdfium2``
(``docs/research/2026-12-11-spacing/RESULTS.md``).

Architecture:
- ``read_page_glyphs(pdf, page_index)`` is the sole PDFium/ctypes I/O boundary,
  cached per ``(sha256, page_index)`` via ``PageGlyphReader``.
- ``assemble_glyphs`` / ``assemble_region_text`` are pure functions over frozen
  ``Glyph`` records, so unit and Hypothesis property tests run without PDFs.
"""

import ctypes
import math
import re
import statistics
import unicodedata
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from proviso.errors import ConfigError, ParseError
from proviso.ingest.blocks import BBox

# Measured B* parameters (docs/research/2026-12-11-spacing/RESULTS.md).
SPACE_K_EM: float = 0.08
LINE_Y_TOL_EM: float = 0.5
OVERLAP_EM: float = 0.25
STREAM_BREAK_EM: float = 0.5
BOX_TOL_PT: float = 1.0
MIN_GLYPH_EM: float = 0.5
BOLD_FONT_WEIGHT_THRESHOLD: int = 600

# PDFium soft/line-end hyphen markers -> ASCII hyphen.
HYPHEN_CODEPOINTS: frozenset[int] = frozenset({0xFFFE, 0x0002, 0x00AD})

# Symbol / Wingdings private-use bullets -> Unicode bullet (U+2022).
PUA_BULLET_CODEPOINTS: frozenset[int] = frozenset({0xF0B7, 0xF0A7, 0xF0D8, 0xF0FC, 0xF06E})

_BULLET_CHAR = "\u2022"
_STANDARD_WHITESPACE_CC: frozenset[int] = frozenset({0x09, 0x0A, 0x0B, 0x0C, 0x0D})
_WHITESPACE_RE: re.Pattern[str] = re.compile(r"\s+")
_AGREEMENT_FOLD_MAP: dict[int, str] = {
    0x2018: "'",  # left single quotation mark
    0x2019: "'",  # right single quotation mark
    0x201C: '"',  # left double quotation mark
    0x201D: '"',  # right double quotation mark
    0x2010: "-",  # hyphen
    0x2011: "-",  # non-breaking hyphen
    0x2012: "-",  # figure dash
    0x2013: "-",  # en dash
    0x2014: "-",  # em dash
    0x2212: "-",  # minus sign
    **dict.fromkeys(PUA_BULLET_CODEPOINTS, _BULLET_CHAR),
}

_GLYPH_CACHE_MAX_PAGES = 512
_PAGE_GLYPH_CACHE: OrderedDict[tuple[str, int], tuple["Glyph", ...]] = OrderedDict()


@dataclass(frozen=True)
class Glyph:
    """One character extracted from a PDF page (PDF points, bottom-left origin)."""

    index: int
    codepoint: int
    generated: bool
    map_error: bool
    tight_left: float
    tight_bottom: float
    tight_right: float
    tight_top: float
    loose_left: float
    loose_bottom: float
    loose_right: float
    loose_top: float
    origin_x: float
    origin_y: float
    em: float
    font_weight: int | None = None
    font_name: str | None = None

    @property
    def tight_center(self) -> tuple[float, float]:
        """Return ``(cx, cy)`` of the tight bounding box in bottom-left points."""
        return (
            (self.tight_left + self.tight_right) / 2.0,
            (self.tight_bottom + self.tight_top) / 2.0,
        )

    @property
    def is_bold(self) -> bool:
        """Return True when font weight >= 600 or the font name contains ``bold``."""
        if self.font_weight is not None and self.font_weight >= BOLD_FONT_WEIGHT_THRESHOLD:
            return True
        return self.font_name is not None and "bold" in self.font_name.lower()


@dataclass(frozen=True)
class RegionText:
    """Canonical text and diagnostic signals assembled for one PDF region."""

    text: str
    n_chars: int
    n_map_errors: int
    n_private_use: int
    overlap_guard_fired: bool
    text_source: Literal["pdf", "ocr"]
    n_control: int = 0
    font_size: float | None = None
    is_bold: bool | None = None


def clear_glyph_cache() -> None:
    """Clear the process-wide ``(sha256, page_index)`` page-glyph cache."""
    _PAGE_GLYPH_CACHE.clear()


def is_control_codepoint(codepoint: int) -> bool:
    """Return True for non-whitespace ``Cc`` control chars excluding soft-hyphen markers."""
    if codepoint <= 0 or codepoint in HYPHEN_CODEPOINTS or codepoint in _STANDARD_WHITESPACE_CC:
        return False
    return unicodedata.category(chr(codepoint)) == "Cc"


def is_unmapped_pua_codepoint(codepoint: int) -> bool:
    """Return True for Private Use Area (``Co``) codepoints not in the bullet map."""
    if codepoint <= 0 or codepoint in PUA_BULLET_CODEPOINTS:
        return False
    return unicodedata.category(chr(codepoint)) == "Co"


def map_glyph_char(codepoint: int) -> str | None:
    """Map one PDF Unicode codepoint according to the B* character rules.

    - ``U+FFFE``, ``U+0002``, and ``U+00AD`` -> ``"-"`` (checked before ``Cc``).
    - ``U+F0B7``, ``U+F0A7``, ``U+F0D8``, ``U+F0FC``, ``U+F06E`` -> ``"\\u2022"``.
    - Real spaces, whitespace, NUL (``0``), and other ``Cc`` chars -> ``None``
      (they act only as pending-space separators and are never emitted).
    - Everything else is returned verbatim (no NFKC, no quote folding).
    """
    if codepoint <= 0:
        return None
    if codepoint in HYPHEN_CODEPOINTS:
        return "-"
    if codepoint in PUA_BULLET_CODEPOINTS:
        return _BULLET_CHAR
    ch = chr(codepoint)
    if ch.isspace() or unicodedata.category(ch) == "Cc":
        return None
    return ch


def fold_for_agreement(text: str) -> str:
    """Normalise *text* for diagnostic comparison against Docling's string.

    Removes all whitespace and Unicode ``Cc`` control characters (such as
    Docling's stray ``\\x07`` BEL in Star Health list items), folds typographic
    quotes and dashes, and maps Symbol/Wingdings PUA bullets to ``\\u2022``.
    Diagnostic only — canonical text always comes verbatim from the PDF.
    """
    folded = text.translate(_AGREEMENT_FOLD_MAP)
    return "".join(ch for ch in folded if not ch.isspace() and unicodedata.category(ch) != "Cc")


def agrees_with_docling(canonical: str, docling: str) -> bool:
    """Diagnostic check comparing PDF canonical text against Docling's string.

    Strips all whitespace and ``Cc`` control characters, folds quotes/dashes,
    and maps PUA bullets to ``\\u2022`` on both sides so Docling's own artefacts
    (``\\x07``, folded quotes, letter-spaced ``POL ICY WORD INGS``) do not
    obscure genuine character mismatches. This is a diagnostic only; canonical
    text is always the PDF's.
    """
    return fold_for_agreement(canonical) == fold_for_agreement(docling)


def read_page_glyphs(pdf: Any, page_index: int) -> tuple[Glyph, ...]:
    """Extract all character ``Glyph`` records from 0-based *page_index* of *pdf*.

    This is the sole ``pypdfium2.raw`` / ``ctypes`` I/O entry point. ``pypdfium2``
    does not ship PEP 561 type stubs, so narrow ``pyright`` ignores and typed
    ``cast`` bindings are scoped directly to the C-API functions below.
    """
    import pypdfium2.raw as pdfium_c  # pyright: ignore[reportMissingTypeStubs]

    matrix_cls = cast(
        Callable[[], Any],
        pdfium_c.FS_MATRIX,  # pyright: ignore[reportUnknownMemberType]
    )
    get_unicode = cast(
        Callable[..., int],
        pdfium_c.FPDFText_GetUnicode,  # pyright: ignore[reportUnknownMemberType]
    )
    is_generated = cast(
        Callable[..., int],
        pdfium_c.FPDFText_IsGenerated,  # pyright: ignore[reportUnknownMemberType]
    )
    has_map_error = cast(
        Callable[..., int],
        pdfium_c.FPDFText_HasUnicodeMapError,  # pyright: ignore[reportUnknownMemberType]
    )
    get_font_size = cast(
        Callable[..., float],
        pdfium_c.FPDFText_GetFontSize,  # pyright: ignore[reportUnknownMemberType]
    )
    get_matrix = cast(
        Callable[..., int],
        pdfium_c.FPDFText_GetMatrix,  # pyright: ignore[reportUnknownMemberType]
    )
    get_char_origin = cast(
        Callable[..., int],
        pdfium_c.FPDFText_GetCharOrigin,  # pyright: ignore[reportUnknownMemberType]
    )
    get_font_weight = cast(
        Callable[..., int],
        pdfium_c.FPDFText_GetFontWeight,  # pyright: ignore[reportUnknownMemberType]
    )
    get_font_info = cast(
        Callable[..., int],
        pdfium_c.FPDFText_GetFontInfo,  # pyright: ignore[reportUnknownMemberType]
    )

    page: Any = pdf[page_index]
    textpage: Any = None
    try:
        textpage = page.get_textpage()
        raw_tp: Any = textpage.raw
        char_count = int(textpage.count_chars())
        if char_count <= 0:
            return ()

        # Reuse ctypes output structs/buffers across characters on the page.
        matrix: Any = matrix_cls()
        ox = ctypes.c_double()
        oy = ctypes.c_double()
        font_buf = ctypes.create_string_buffer(256)
        glyphs: list[Glyph] = []

        for idx in range(char_count):
            cp = int(get_unicode(raw_tp, idx))
            generated = int(is_generated(raw_tp, idx)) == 1
            map_error = int(has_map_error(raw_tp, idx)) == 1
            tl, tb, tr, tt = textpage.get_charbox(idx, loose=False)
            ll, lb, lr, lt = textpage.get_charbox(idx, loose=True)

            font_size = float(get_font_size(raw_tp, idx))
            ok_matrix = int(get_matrix(raw_tp, idx, ctypes.byref(matrix)))
            if ok_matrix:
                det = abs(float(matrix.a) * float(matrix.d) - float(matrix.b) * float(matrix.c))
                em = font_size * math.sqrt(det) if det > 0.0 else font_size
            else:
                em = font_size

            ok_origin = int(get_char_origin(raw_tp, idx, ctypes.byref(ox), ctypes.byref(oy)))
            origin_x = float(ox.value) if ok_origin else float(tl)
            origin_y = float(oy.value) if ok_origin else float(tb)

            weight_raw = int(get_font_weight(raw_tp, idx))
            font_weight = weight_raw if weight_raw > 0 else None

            font_len = int(get_font_info(raw_tp, idx, font_buf, len(font_buf), None))
            font_name = (
                font_buf.value.decode("utf-8", errors="replace").strip() or None
                if font_len > 0
                else None
            )

            glyphs.append(
                Glyph(
                    index=idx,
                    codepoint=cp,
                    generated=generated,
                    map_error=map_error,
                    tight_left=float(tl),
                    tight_bottom=float(tb),
                    tight_right=float(tr),
                    tight_top=float(tt),
                    loose_left=float(ll),
                    loose_bottom=float(lb),
                    loose_right=float(lr),
                    loose_top=float(lt),
                    origin_x=origin_x,
                    origin_y=origin_y,
                    em=em,
                    font_weight=font_weight,
                    font_name=font_name,
                )
            )
        return tuple(glyphs)
    finally:
        if textpage is not None:
            textpage.close()
        page.close()


class PageGlyphReader:
    """Context manager opening a PDF once and caching page glyphs by ``(sha256, page_index)``."""

    def __init__(self, path: Path, *, sha256: str) -> None:
        if not path.is_file():
            raise ConfigError(f"PDF file not found: {path}")
        self._path = path
        self._sha256 = sha256
        self._pdf: Any = None
        self._page_count: int = 0

    @property
    def page_count(self) -> int:
        """Return total pages in the open PDF."""
        return self._page_count

    def __enter__(self) -> "PageGlyphReader":
        import pypdfium2 as pdfium  # pyright: ignore[reportMissingTypeStubs]

        try:
            self._pdf = pdfium.PdfDocument(self._path)
            self._page_count = len(self._pdf)
        except Exception as exc:
            raise ParseError(
                f"Failed to open PDF {self._path} with pypdfium2: {exc}",
                details={"path": str(self._path)},
            ) from exc
        return self

    def __exit__(self, *_exc_info: object) -> None:
        if self._pdf is not None:
            self._pdf.close()
            self._pdf = None

    def get_page(self, page_index: int) -> tuple[Glyph, ...]:
        """Return cached glyphs for 0-based *page_index*, extracting on cache miss."""
        cache_key = (self._sha256, page_index)
        cached = _PAGE_GLYPH_CACHE.get(cache_key)
        if cached is not None:
            _PAGE_GLYPH_CACHE.move_to_end(cache_key)
            return cached

        if self._pdf is None:
            raise ParseError("PageGlyphReader must be used inside a 'with' block.")
        glyphs = read_page_glyphs(self._pdf, page_index)
        _PAGE_GLYPH_CACHE[cache_key] = glyphs
        while len(_PAGE_GLYPH_CACHE) > _GLYPH_CACHE_MAX_PAGES:
            _PAGE_GLYPH_CACHE.popitem(last=False)
        return glyphs

    def all_pages_1based(self) -> dict[int, tuple[Glyph, ...]]:
        """Return a 1-based ``{page_no: glyphs}`` mapping for every page in the PDF."""
        return {idx + 1: self.get_page(idx) for idx in range(self._page_count)}


def _cluster_lines(glyphs: Sequence[Glyph]) -> list[list[Glyph]]:
    """Group glyphs into visual lines ordered top-to-bottom (descending ``origin_y``)."""
    ordered = sorted(glyphs, key=lambda g: (-g.origin_y, g.origin_x, g.index))
    lines: list[tuple[float, float, list[Glyph]]] = []

    for glyph in ordered:
        placed = False
        for idx, (line_y, line_em, members) in enumerate(lines):
            tol = LINE_Y_TOL_EM * max(glyph.em, line_em, MIN_GLYPH_EM)
            if abs(glyph.origin_y - line_y) <= tol:
                members.append(glyph)
                # Keep representative baseline stable using the first/larger glyph's em.
                if glyph.em > line_em:
                    lines[idx] = (line_y, glyph.em, members)
                placed = True
                break
        if not placed:
            lines.append((glyph.origin_y, glyph.em, [glyph]))

    lines.sort(key=lambda entry: -entry[0])
    return [members for _, _, members in lines]


def _apply_overlap_guard(line: Sequence[Glyph]) -> tuple[list[list[Glyph]], bool]:
    """Detect overlapping runs on one baseline and rebuild in char-index order if needed."""
    by_x = sorted(line, key=lambda g: (g.origin_x, g.index))
    running_max_right: float | None = None
    overlapped = False

    for glyph in by_x:
        if map_glyph_char(glyph.codepoint) is None:
            continue
        em = max(glyph.em, MIN_GLYPH_EM)
        if running_max_right is not None and glyph.loose_left < running_max_right - OVERLAP_EM * em:
            overlapped = True
            break
        running_max_right = (
            glyph.loose_right
            if running_max_right is None
            else max(running_max_right, glyph.loose_right)
        )

    if not overlapped:
        return [by_x], False

    by_stream = sorted(line, key=lambda g: g.index)
    sublines: list[list[Glyph]] = []
    current: list[Glyph] = []
    prev_visible_ox: float | None = None

    for glyph in by_stream:
        is_visible = map_glyph_char(glyph.codepoint) is not None
        if is_visible and prev_visible_ox is not None:
            em = max(glyph.em, MIN_GLYPH_EM)
            if glyph.origin_x < prev_visible_ox - STREAM_BREAK_EM * em:
                if current:
                    sublines.append(current)
                current = []
                prev_visible_ox = None
        current.append(glyph)
        if is_visible:
            prev_visible_ox = glyph.origin_x

    if current:
        sublines.append(current)
    return sublines, True


def _render_subline(subline: Sequence[Glyph]) -> str:
    """Insert spaces on one ordered sub-line using the line-relative B* rule."""
    events: list[tuple[str, float | None, bool]] = []
    running_max_right: float | None = None
    pending_space = False

    for glyph in subline:
        ch = map_glyph_char(glyph.codepoint)
        if ch is None:
            if running_max_right is not None:
                pending_space = True
            continue
        if running_max_right is None:
            events.append((ch, None, False))
            running_max_right = glyph.loose_right
            pending_space = False
        else:
            em = max(glyph.em, MIN_GLYPH_EM)
            gap_em = (glyph.loose_left - running_max_right) / em
            events.append((ch, gap_em, pending_space))
            running_max_right = max(running_max_right, glyph.loose_right)
            pending_space = False

    if not events:
        return ""

    non_pending_gaps = [gap for _, gap, pend in events if gap is not None and not pend]
    median_gap = max(0.0, statistics.median(non_pending_gaps)) if non_pending_gaps else 0.0

    parts: list[str] = []
    for ch, gap_em, pend in events:
        if gap_em is not None and (pend or (gap_em - median_gap) > SPACE_K_EM):
            parts.append(" ")
        parts.append(ch)
    return "".join(parts)


def _join_rendered_lines(lines: Sequence[str]) -> str:
    """Join lines: keep line-end hyphens with no space, join other lines with one space."""
    joined = ""
    for raw_line in lines:
        line = _WHITESPACE_RE.sub(" ", raw_line).strip()
        if not line:
            continue
        if not joined:
            joined = line
        elif joined.endswith("-"):
            joined = f"{joined}{line}"
        else:
            joined = f"{joined} {line}"
    return _WHITESPACE_RE.sub(" ", joined).strip()


def assemble_glyphs(
    selected: Sequence[Glyph],
    *,
    fallback_text: str = "",
) -> RegionText:
    """Assemble verbatim canonical text from pre-selected *selected* glyphs using B*.

    Pure function (zero I/O). If *selected* contains no visible glyphs, returns
    *fallback_text* with ``text_source="ocr"``. Never applies NFKC or quote folding.
    """
    visible: list[Glyph] = []
    n_map_errors = 0
    n_control = 0
    n_private_use = 0

    for glyph in selected:
        if glyph.map_error:
            n_map_errors += 1
        if is_control_codepoint(glyph.codepoint):
            n_control += 1
        if is_unmapped_pua_codepoint(glyph.codepoint):
            n_private_use += 1
        if map_glyph_char(glyph.codepoint) is not None:
            visible.append(glyph)

    if not visible:
        return RegionText(
            text=fallback_text,
            n_chars=0,
            n_map_errors=n_map_errors,
            n_private_use=n_private_use,
            overlap_guard_fired=False,
            text_source="ocr",
            n_control=n_control,
            font_size=None,
            is_bold=None,
        )

    overlap_guard_fired = False
    rendered_lines: list[str] = []
    for line in _cluster_lines(selected):
        sublines, fired = _apply_overlap_guard(line)
        if fired:
            overlap_guard_fired = True
        for subline in sublines:
            rendered = _render_subline(subline)
            if rendered:
                rendered_lines.append(rendered)

    canonical_text = _join_rendered_lines(rendered_lines)
    median_em = round(statistics.median(g.em for g in visible), 2)
    is_bold = sum(1 for g in visible if g.is_bold) * 2 >= len(visible)

    return RegionText(
        text=canonical_text,
        n_chars=len(visible),
        n_map_errors=n_map_errors,
        n_private_use=n_private_use,
        overlap_guard_fired=overlap_guard_fired,
        text_source="pdf",
        n_control=n_control,
        font_size=median_em,
        is_bold=is_bold,
    )


def assemble_region_text(
    glyphs: Sequence[Glyph],
    bbox_bl: BBox,
    *,
    fallback_text: str = "",
) -> RegionText:
    """Assemble verbatim canonical text for bottom-left *bbox_bl* using B*.

    Pure function (zero I/O):
    - Selects non-generated glyphs with ``em >= MIN_GLYPH_EM`` whose tight-box
      centre lies inside *bbox_bl* expanded by ``BOX_TOL_PT`` (1.0 pt).
    - Delegates line assembly to ``assemble_glyphs``.
    - Never applies NFKC or quote folding.
    """
    x_min = min(bbox_bl.left, bbox_bl.right) - BOX_TOL_PT
    x_max = max(bbox_bl.left, bbox_bl.right) + BOX_TOL_PT
    y_min = min(bbox_bl.bottom, bbox_bl.top) - BOX_TOL_PT
    y_max = max(bbox_bl.bottom, bbox_bl.top) + BOX_TOL_PT

    selected = [
        glyph
        for glyph in glyphs
        if not glyph.generated
        and glyph.em >= MIN_GLYPH_EM
        and x_min <= glyph.tight_center[0] <= x_max
        and y_min <= glyph.tight_center[1] <= y_max
    ]
    return assemble_glyphs(selected, fallback_text=fallback_text)
