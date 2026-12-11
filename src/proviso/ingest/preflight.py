"""Per-page PDF text-layer preflight and broken-font / garble detection.

Runs on ``pypdfium2`` glyphs before Docling conversion so scanned (textless) and
broken-CMap (garbled) pages are identified deterministically and routed to
``text_source="ocr"``. Thresholds below are initial values to be tuned on the
6-document dev set in M1.2b (draft 06b).
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from proviso.ingest.corpus import sha256_file
from proviso.ingest.textlayer import (
    Glyph,
    PageGlyphReader,
    is_control_codepoint,
    is_unmapped_pua_codepoint,
    map_glyph_char,
)

# Initial thresholds (to be tuned in M1.2b on the 6-PDF dev set only).
MIN_TEXT_CHARS_PER_PAGE: int = 20
MAX_MAP_ERROR_RATE: float = 0.02  # > 2% Unicode map errors -> garbled
MAX_CTRL_PUA_RATE: float = 0.0005  # > 0.5 per mille ctrl + unmapped PUA -> garbled
MIN_WORDLIKE_ALPHA_SHARE: float = 0.60  # < 60% word-like alphabetic tokens -> garbled
MIN_ALPHA_TOKENS_FOR_WORD_CHECK: int = 10

_ALPHA_TOKEN_RE: re.Pattern[str] = re.compile(r"[A-Za-z]+")
_VOWELS: frozenset[str] = frozenset("aeiouy")


@dataclass(frozen=True)
class PagePreflight:
    """Text-layer quality statistics for one 1-based PDF page."""

    page: int
    n_chars: int
    n_non_ws_chars: int
    n_map_errors: int
    n_control: int
    n_private_use: int
    wordlike_share: float | None
    textless: bool
    garbled: bool
    garble_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-ready mapping."""
        return {
            "page": self.page,
            "n_chars": self.n_chars,
            "n_non_ws_chars": self.n_non_ws_chars,
            "n_map_errors": self.n_map_errors,
            "n_control": self.n_control,
            "n_private_use": self.n_private_use,
            "wordlike_share": (
                round(self.wordlike_share, 4) if self.wordlike_share is not None else None
            ),
            "textless": self.textless,
            "garbled": self.garbled,
            "garble_reasons": list(self.garble_reasons),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PagePreflight":
        """Reconstruct a ``PagePreflight`` from ``to_dict()`` output."""
        raw_share = data.get("wordlike_share")
        return cls(
            page=int(data["page"]),
            n_chars=int(data["n_chars"]),
            n_non_ws_chars=int(data["n_non_ws_chars"]),
            n_map_errors=int(data["n_map_errors"]),
            n_control=int(data["n_control"]),
            n_private_use=int(data["n_private_use"]),
            wordlike_share=float(raw_share) if raw_share is not None else None,
            textless=bool(data["textless"]),
            garbled=bool(data["garbled"]),
            garble_reasons=tuple(str(r) for r in data.get("garble_reasons", ())),
        )


@dataclass(frozen=True)
class PreflightReport:
    """Document-level aggregation of per-page PDF preflight checks."""

    pages: tuple[PagePreflight, ...]
    textless_pages: tuple[int, ...]
    garbled_pages: tuple[int, ...]

    @property
    def ocr_fallback_pages(self) -> frozenset[int]:
        """Return the set of 1-based pages whose regions must use Docling OCR text."""
        return frozenset(self.textless_pages) | frozenset(self.garbled_pages)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-ready mapping."""
        return {
            "pages": [page.to_dict() for page in self.pages],
            "textless_pages": list(self.textless_pages),
            "garbled_pages": list(self.garbled_pages),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PreflightReport":
        """Reconstruct a ``PreflightReport`` from ``to_dict()`` output."""
        return cls(
            pages=tuple(PagePreflight.from_dict(p) for p in data.get("pages", ())),
            textless_pages=tuple(int(p) for p in data.get("textless_pages", ())),
            garbled_pages=tuple(int(p) for p in data.get("garbled_pages", ())),
        )


def _is_wordlike(token: str) -> bool:
    """Return True when an alphabetic token has length 2..20 and contains a vowel."""
    if not (2 <= len(token) <= 20):
        return False
    return any(ch in _VOWELS for ch in token.lower())


def preflight_page_glyphs(
    page: int,
    glyphs: Sequence[Glyph],
    *,
    min_text_chars: int = MIN_TEXT_CHARS_PER_PAGE,
    max_map_error_rate: float = MAX_MAP_ERROR_RATE,
    max_ctrl_pua_rate: float = MAX_CTRL_PUA_RATE,
    min_wordlike_share: float = MIN_WORDLIKE_ALPHA_SHARE,
    min_alpha_tokens: int = MIN_ALPHA_TOKENS_FOR_WORD_CHECK,
) -> PagePreflight:
    """Compute preflight stats for one page from its extracted ``Glyph`` sequence."""
    n_chars = 0
    n_non_ws_chars = 0
    n_map_errors = 0
    n_control = 0
    n_private_use = 0
    stream_parts: list[str] = []

    for glyph in glyphs:
        if glyph.generated:
            continue
        n_chars += 1
        if glyph.map_error:
            n_map_errors += 1
        if is_control_codepoint(glyph.codepoint):
            n_control += 1
        if is_unmapped_pua_codepoint(glyph.codepoint):
            n_private_use += 1

        mapped = map_glyph_char(glyph.codepoint)
        if mapped is not None:
            n_non_ws_chars += 1
            stream_parts.append(mapped)
        else:
            stream_parts.append(" ")

    textless = n_non_ws_chars < min_text_chars

    alpha_tokens = _ALPHA_TOKEN_RE.findall("".join(stream_parts))
    wordlike_share: float | None = None
    if len(alpha_tokens) >= min_alpha_tokens:
        wordlike_count = sum(1 for tok in alpha_tokens if _is_wordlike(tok))
        wordlike_share = wordlike_count / len(alpha_tokens)

    reasons: list[str] = []
    if not textless and n_chars > 0:
        if (n_map_errors / n_chars) > max_map_error_rate:
            reasons.append("map_errors")
        if ((n_control + n_private_use) / n_chars) > max_ctrl_pua_rate:
            reasons.append("ctrl_pua")
        if wordlike_share is not None and wordlike_share < min_wordlike_share:
            reasons.append("low_wordlike")

    return PagePreflight(
        page=page,
        n_chars=n_chars,
        n_non_ws_chars=n_non_ws_chars,
        n_map_errors=n_map_errors,
        n_control=n_control,
        n_private_use=n_private_use,
        wordlike_share=wordlike_share,
        textless=textless,
        garbled=bool(reasons),
        garble_reasons=tuple(reasons),
    )


def preflight_pdf(
    path: Path,
    *,
    sha256: str | None = None,
    min_text_chars: int = MIN_TEXT_CHARS_PER_PAGE,
) -> PreflightReport:
    """Run per-page preflight across every page of PDF *path*."""
    resolved_sha = sha256 if sha256 is not None else sha256_file(path)
    pages: list[PagePreflight] = []
    textless_pages: list[int] = []
    garbled_pages: list[int] = []

    with PageGlyphReader(path, sha256=resolved_sha) as reader:
        for page_idx in range(reader.page_count):
            page_no = page_idx + 1
            stats = preflight_page_glyphs(
                page_no,
                reader.get_page(page_idx),
                min_text_chars=min_text_chars,
            )
            pages.append(stats)
            if stats.textless:
                textless_pages.append(page_no)
            if stats.garbled:
                garbled_pages.append(page_no)

    return PreflightReport(
        pages=tuple(pages),
        textless_pages=tuple(textless_pages),
        garbled_pages=tuple(garbled_pages),
    )
