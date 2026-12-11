"""Generic furniture stripping, search-only normalisation, and INR / IRDAI helpers.

Zero I/O, zero LLM calls. Canonical clause text comes verbatim from
``textlayer.py`` and is never NFKC- or quote-normalised. ``search_normalize`` is
for M2's BM25 index and query pipeline only.
"""

import re
import statistics
import unicodedata
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from typing import Any

from proviso.ingest.blocks import BBox, Block, BlockLabel, ParsedDocument, Span

# Generic furniture thresholds (zero insurer-specific regexes).
FURNITURE_REPEAT_RATIO: float = 0.40
FURNITURE_MIN_REPEAT_PAGES: int = 3
FURNITURE_Y_TOL_RATIO: float = 0.02
EDGE_BAND_RATIO: float = 0.08
_MAX_SAMPLES: int = 10

_DIGITS_RE: re.Pattern[str] = re.compile(r"\d+")
_WHITESPACE_RE: re.Pattern[str] = re.compile(r"\s+")
_CLAUSE_NUMBER_PREFIX_RE: re.Pattern[str] = re.compile(
    r"^\s*(?:\(?[0-9]+(?:\.[0-9]+)*[.)]?|\(?[a-z]{1,3}[.)]|\(?[ivxlc]+[.)])\s"
)
_PAGE_OF_RE: re.Pattern[str] = re.compile(
    r"^\s*(?:page\s*)?\d+\s*(?:of|/)\s*\d+\s*$",
    re.IGNORECASE,
)
_BARE_PAGE_NUM_RE: re.Pattern[str] = re.compile(
    r"^\s*(?:page\s*)?\d+\s*$",
    re.IGNORECASE,
)

# Search-only folding map using explicit Unicode escapes (keeps Ruff RUF001 clean).
_SEARCH_TRANSLATION: dict[int, str] = {
    0x2018: "'",  # left single quotation mark
    0x2019: "'",  # right single quotation mark
    0x201C: '"',  # left double quotation mark
    0x201D: '"',  # right double quotation mark
    0x00AD: "",  # soft hyphen
    0x2011: "-",  # non-breaking hyphen
    0x2012: "-",  # figure dash
    0x2013: "-",  # en dash
    0x2014: "-",  # em dash
}
_HYPHEN_SPACE_BREAK_RE: re.Pattern[str] = re.compile(r"(?<=\w)-\s+(?=\w)")

# Indian currency amount pattern (anchored to reject prose, percentages, and ranges).
_INR_PATTERN: re.Pattern[str] = re.compile(
    r"^\s*"
    r"(?:(?:Rs\.?|INR|Rupees|\u20b9)\s*)?"
    r"(?P<number>\d+(?:,\d+)*(?:\.\d+)?)"
    r"(?:\s*(?P<unit>lakh(?:\(s\)|s)?|lac(?:\(s\)|s)?|crore(?:\(s\)|s)?|cr\.?))?"
    r"(?:\s*/-)?"
    r"\s*$",
    re.IGNORECASE,
)
_PLAIN_DIGITS_RE: re.Pattern[str] = re.compile(r"^\d+$")
_INDIAN_GROUPING_RE: re.Pattern[str] = re.compile(r"^\d{1,2}(?:,\d{2})*,\d{3}$")
_WESTERN_GROUPING_RE: re.Pattern[str] = re.compile(r"^\d{1,3}(?:,\d{3})+$")
_PERCENT_HINT_RE: re.Pattern[str] = re.compile(r"%|per\s*cent", re.IGNORECASE)

# IRDAI standardized exclusion codes: strictly Excl01 through Excl18.
_EXCL_CODE_RE: re.Pattern[str] = re.compile(
    r"(?<!\w)(?:code\s*[-:\u2013\u2014.]*\s*)?excl\.?\s*[-:\u2013\u2014.]*\s*0*(\d+)(?!\w)",
    re.IGNORECASE,
)
_IRDAI_EXCL_MIN = 1
_IRDAI_EXCL_MAX = 18


@dataclass(frozen=True)
class FurnitureReport:
    """Summary of repeating page headers, footers, and page numbers removed."""

    removed_total: int
    by_reason: dict[str, int]
    samples: tuple[str, ...]
    removed_spans: tuple[Span, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize counts and sample snippets for logs and ``QualityReport``."""
        return {
            "removed_total": self.removed_total,
            "by_reason": dict(self.by_reason),
            "samples": list(self.samples),
        }


def mask_digits(text: str) -> str:
    """Collapse whitespace, case-fold, and replace digit runs with ``#``."""
    collapsed = _WHITESPACE_RE.sub(" ", text).strip().casefold()
    return _DIGITS_RE.sub("#", collapsed)


def _center_y_ratio(bbox: BBox) -> float | None:
    if bbox.page_height is None or bbox.page_height <= 0.0:
        return None
    return ((bbox.top + bbox.bottom) / 2.0) / bbox.page_height


def _is_in_edge_band(bbox: BBox) -> bool:
    """Return True if *bbox* sits in the top or bottom 8% vertical edge band."""
    if bbox.page_height is None or bbox.page_height <= 0.0:
        return False
    center_y = ((bbox.top + bbox.bottom) / 2.0) / bbox.page_height
    return center_y <= EDGE_BAND_RATIO or center_y >= (1.0 - EDGE_BAND_RATIO)


def _is_clause_numbered_block(block: Block) -> bool:
    """Return True when *block* carries clause numbering (meaningful content, never furniture)."""
    if block.label == BlockLabel.LIST_ITEM:
        return True
    if block.marker is not None and bool(block.marker.strip()):
        return True
    return _CLAUSE_NUMBER_PREFIX_RE.match(block.text) is not None


def detect_repeated_furniture_block_ids(
    blocks: Sequence[Block],
    page_count: int,
    *,
    repeat_ratio: float = FURNITURE_REPEAT_RATIO,
    min_pages: int = FURNITURE_MIN_REPEAT_PAGES,
    y_tol_ratio: float = FURNITURE_Y_TOL_RATIO,
) -> set[str]:
    """Identify text blocks whose masked text repeats at a stable vertical height.

    Runs on non-table text blocks only (tables and repeated table header rows are
    never touched). Clause numbering is meaningful content, never furniture: any
    block with a ``marker``, any ``BlockLabel.LIST_ITEM``, and any block whose
    text starts with a clause-number token (such as ``4.1 ``, ``1. ``, ``(a) ``,
    or ``iv. ``) is excluded so digit masking cannot collapse distinct numbered
    clauses into a false repetition group. A remaining group fires when the same
    digit-masked, whitespace-collapsed text appears on >= *repeat_ratio* of pages
    AND on >= *min_pages* distinct pages, with each occurrence's centre y within
    ``± y_tol_ratio`` of that group's median centre y — at *any* height.
    """
    if page_count < min_pages:
        return set()

    groups: dict[str, list[tuple[str, int, float]]] = defaultdict(list)
    for block in blocks:
        if block.label in {
            BlockLabel.TABLE,
            BlockLabel.PAGE_HEADER,
            BlockLabel.PAGE_FOOTER,
            BlockLabel.LIST_ITEM,
        }:
            continue
        if _is_clause_numbered_block(block):
            continue
        masked = mask_digits(block.text)
        if not masked:
            continue
        y_ratio = _center_y_ratio(block.bbox)
        if y_ratio is None:
            continue
        groups[masked].append((block.block_id, block.page, y_ratio))

    repeated_ids: set[str] = set()
    for entries in groups.values():
        if len(entries) < min_pages:
            continue
        median_y = statistics.median(y for _, _, y in entries)
        stable = [
            (block_id, page) for block_id, page, y in entries if abs(y - median_y) <= y_tol_ratio
        ]
        distinct_pages = {page for _, page in stable}
        if len(distinct_pages) >= min_pages and (len(distinct_pages) / page_count) >= repeat_ratio:
            for block_id, _ in stable:
                repeated_ids.add(block_id)

    return repeated_ids


def _is_generic_page_number(block: Block) -> bool:
    """Match generic pagination blocks (``Page 3 of 42``, ``3 / 42``, or edge bare numbers)."""
    text = _WHITESPACE_RE.sub(" ", block.text).strip()
    if not text:
        return False
    if _PAGE_OF_RE.match(text):
        return True
    return _is_in_edge_band(block.bbox) and _BARE_PAGE_NUM_RE.match(text) is not None


def strip_page_furniture(doc: ParsedDocument) -> tuple[ParsedDocument, FurnitureReport]:
    """Remove page headers, footers, repeating banners, and page numbers generically.

    Contract:
    1. Drops blocks Docling labelled ``page_header`` or ``page_footer``
       (``reason="docling_label"``).
    2. Drops non-table, non-numbered text blocks flagged by
       ``detect_repeated_furniture_block_ids`` (digit-masked text on >= 40% of
       pages and >= 3 pages, stable centre y within ± 2% of page height, at any
       height: ``reason="repeated_text"``). Clause numbering is meaningful
       content, never furniture.
    3. Drops generic page numbers (``Page x of y`` / ``x / y`` anywhere, or bare
       page numbers in the top/bottom 8% edge bands: ``reason="page_number"``).
    4. Never touches ``TableBlock``s or table header rows, and never uses
       insurer-specific regexes (a body clause mentioning the UIN is kept).
    """
    repeated_ids = detect_repeated_furniture_block_ids(doc.blocks, doc.page_count)

    kept: list[Block] = []
    removed_spans: list[Span] = []
    by_reason: dict[str, int] = {}
    samples: list[str] = []
    seen_samples: set[str] = set()

    def _record_removal(reason: str, block: Block) -> None:
        by_reason[reason] = by_reason.get(reason, 0) + 1
        removed_spans.extend(block.spans)
        snippet = _WHITESPACE_RE.sub(" ", block.text).strip()[:120]
        if snippet and snippet not in seen_samples and len(samples) < _MAX_SAMPLES:
            seen_samples.add(snippet)
            samples.append(snippet)

    for block in doc.blocks:
        if block.label in {BlockLabel.PAGE_HEADER, BlockLabel.PAGE_FOOTER}:
            _record_removal("docling_label", block)
            continue

        if block.label != BlockLabel.TABLE:
            if block.block_id in repeated_ids:
                _record_removal("repeated_text", block)
                continue
            if _is_generic_page_number(block):
                _record_removal("page_number", block)
                continue

        kept.append(block)

    report = FurnitureReport(
        removed_total=sum(by_reason.values()),
        by_reason=by_reason,
        samples=tuple(samples),
        removed_spans=tuple(removed_spans),
    )
    return replace(doc, blocks=tuple(kept)), report


def search_normalize(text: str) -> str:
    """Normalise text strictly for BM25 indexing, query matching, and quote diffs.

    NEVER run this on stored canonical clause text. Contract:
    - Applies Unicode NFKC and ``casefold()`` (followed by NFKC for full Unicode
      idempotence).
    - Normalises line endings, strips soft hyphens, folds curly quotes and
      en/em/figure/non-breaking dashes to ASCII equivalents.
    - Joins ``(?<=\\w)-\\s+(?=\\w)`` -> ``"-"`` without touching spaced dashes
      such as ``1 - preamble``.
    - Collapses all whitespace runs to single spaces and strips ends.
    - Strictly idempotent: ``search_normalize(search_normalize(x)) == search_normalize(x)``.
    """
    value = unicodedata.normalize("NFKC", text)
    value = value.casefold()
    value = unicodedata.normalize("NFKC", value)
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = value.translate(_SEARCH_TRANSLATION)
    value = _HYPHEN_SPACE_BREAK_RE.sub("-", value)
    return _WHITESPACE_RE.sub(" ", value).strip()


def _has_valid_digit_grouping(int_part: str) -> bool:
    if "," not in int_part:
        return _PLAIN_DIGITS_RE.match(int_part) is not None
    return (
        _INDIAN_GROUPING_RE.match(int_part) is not None
        or _WESTERN_GROUPING_RE.match(int_part) is not None
    )


def _unit_multiplier(unit: str | None) -> Decimal:
    if unit is None:
        return Decimal(1)
    lowered = unit.lower().rstrip(".")
    if lowered.startswith(("lakh", "lac")):
        return Decimal(100_000)
    if lowered.startswith(("crore", "cr")):
        return Decimal(10_000_000)
    return Decimal(1)


def parse_inr(text: str) -> int | None:
    """Parse an Indian rupee amount string into an exact integer INR, or ``None``.

    Contract:
    - Handles ``Rs.``, ``INR``, ``Rupees``, ``\\u20b9``, optional ``/-``,
      Indian (``10,00,000``) and Western (``1,000,000``) grouping, and
      ``Lakh``/``Lac``/``Crore``/``Cr`` multipliers (including decimals like
      ``1.5 lakh``).
    - Uses ``Decimal`` (never float) and verifies exact integrality.
    - Returns ``None`` on percentages, negative values, ranges, prose with
      multiple amounts, malformed comma grouping, or fractional INR.
    """
    normalized = unicodedata.normalize("NFKC", text).strip()
    if not normalized or _PERCENT_HINT_RE.search(normalized):
        return None

    match = _INR_PATTERN.match(normalized)
    if match is None:
        return None

    raw_number = match.group("number")
    int_part, _, frac_part = raw_number.partition(".")
    if not _has_valid_digit_grouping(int_part):
        return None

    clean_number = int_part.replace(",", "")
    if frac_part:
        clean_number = f"{clean_number}.{frac_part}"

    try:
        total = Decimal(clean_number) * _unit_multiplier(match.group("unit"))
    except InvalidOperation:
        return None

    if total < 0 or total != total.to_integral_value():
        return None
    return int(total)


def normalize_excl_code(text: str) -> str | None:
    """Normalise an IRDAI standard exclusion code to ``Excl01``..``Excl18``, or ``None``.

    Contract:
    - Accepts variants such as ``Code-Excl04``, ``Code - Excl 04``,
      ``Code: Excl04``, ``(Code-Excl04)``, and ``Excl. 4``.
    - Accepts ONLY integers 1..18 (the 18 standard IRDAI exclusion codes from
      ``IRDAI/HLT/REG/CIR/177/09/2019``: 01-03 waiting periods, 04-18 permanent
      exclusions). Returns ``None`` for values outside 01..18 or when multiple
      distinct exclusion codes appear in the same string.
    """
    normalized = unicodedata.normalize("NFKC", text)
    matches = _EXCL_CODE_RE.findall(normalized)
    if not matches:
        return None

    resolved: set[str] = set()
    for digits in matches:
        num = int(digits)
        if not (_IRDAI_EXCL_MIN <= num <= _IRDAI_EXCL_MAX):
            return None
        resolved.add(f"Excl{num:02d}")

    if len(resolved) != 1:
        return None
    return next(iter(resolved))
