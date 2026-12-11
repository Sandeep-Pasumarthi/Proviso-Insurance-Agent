"""Docling-independent intermediate representation for parsed policy PDFs.

Downstream stages (``normalize.py``, ``quality.py``, M1.3 ``clause_tree.py``,
M1.4 enrichment) operate exclusively on these frozen dataclasses and never
import Docling types.
"""

import json
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from docling_core.types.doc.document import DoclingDocument

    from proviso.ingest.quality import QualityReport
    from proviso.ingest.textlayer import Glyph

TextSource = Literal["pdf", "ocr"]
type _RegionKey = tuple[str, int, int]

CELL_WIDEN_PAD_PT: float = 3.0


class BlockLabel(StrEnum):
    """Canonical block labels mapped from Docling's ``DocItemLabel``."""

    HEADING = "heading"
    TEXT = "text"
    LIST_ITEM = "list_item"
    TABLE = "table"
    FOOTNOTE = "footnote"
    PAGE_HEADER = "page_header"
    PAGE_FOOTER = "page_footer"
    CAPTION = "caption"
    OTHER = "other"


@dataclass(frozen=True)
class BBox:
    """Axis-aligned bounding box in top-left page coordinates (``top <= bottom``)."""

    left: float
    top: float
    right: float
    bottom: float
    page_width: float | None = None
    page_height: float | None = None

    def to_bottom_left(self) -> "BBox":
        """Return an equivalent box in PDF bottom-left coordinates (``bottom <= top``).

        Requires ``page_height``; when ``page_height`` is ``None``, returns ``self``.
        """
        if self.page_height is None:
            return self
        return BBox(
            left=self.left,
            top=self.page_height - self.top,
            right=self.right,
            bottom=self.page_height - self.bottom,
            page_width=self.page_width,
            page_height=self.page_height,
        )

    def to_dict(self) -> dict[str, float | None]:
        """Serialize to a JSON/JSONB-ready mapping."""
        return {
            "left": self.left,
            "top": self.top,
            "right": self.right,
            "bottom": self.bottom,
            "page_width": self.page_width,
            "page_height": self.page_height,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BBox":
        """Reconstruct a ``BBox`` from ``to_dict()`` output."""
        pw = data.get("page_width")
        ph = data.get("page_height")
        return cls(
            left=float(data["left"]),
            top=float(data["top"]),
            right=float(data["right"]),
            bottom=float(data["bottom"]),
            page_width=float(pw) if pw is not None else None,
            page_height=float(ph) if ph is not None else None,
        )


_EMPTY_BBOX = BBox(left=0.0, top=0.0, right=0.0, bottom=0.0)


@dataclass(frozen=True)
class Span:
    """One page-level bounding box belonging to a block or table."""

    page: int
    bbox: BBox

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-ready mapping."""
        return {
            "page": self.page,
            "bbox": self.bbox.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Span":
        """Reconstruct a ``Span`` from ``to_dict()`` output."""
        return cls(
            page=int(data["page"]),
            bbox=BBox.from_dict(data["bbox"]),
        )


@dataclass(frozen=True)
class Block:
    """A single layout block in document reading order.

    ``text`` is canonical text extracted from the PDF character layer (or Docling
    OCR text when ``text_source == "ocr"``). ``marker`` carries Docling's
    ``ListItem.marker`` (e.g. ``"4.4.10"``, ``"a."``, ``"iv."``). Heading
    ``level`` is intentionally absent because Docling reports ``level=1`` for
    every section header; M1.3 infers hierarchy from ``marker``/numbering plus
    ``font_size`` and ``is_bold``.
    """

    block_id: str
    label: BlockLabel
    text: str
    docling_text: str
    marker: str | None = None
    spans: tuple[Span, ...] = ()
    font_size: float | None = None
    is_bold: bool | None = None
    text_source: TextSource = "pdf"
    agrees_with_docling: bool = True

    @property
    def page(self) -> int:
        """Return the 1-based starting page of this block."""
        return self.spans[0].page if self.spans else 1

    @property
    def page_end(self) -> int:
        """Return the 1-based ending page of this block."""
        return max(span.page for span in self.spans) if self.spans else 1

    @property
    def bbox(self) -> BBox:
        """Return the primary (first-span) top-left bounding box."""
        return self.spans[0].bbox if self.spans else _EMPTY_BBOX

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-ready mapping."""
        return {
            "block_id": self.block_id,
            "label": self.label.value,
            "text": self.text,
            "docling_text": self.docling_text,
            "marker": self.marker,
            "spans": [span.to_dict() for span in self.spans],
            "font_size": self.font_size,
            "is_bold": self.is_bold,
            "text_source": self.text_source,
            "agrees_with_docling": self.agrees_with_docling,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Block":
        """Reconstruct a ``Block`` from ``to_dict()`` output."""
        raw_source = str(data.get("text_source", "pdf"))
        text_source: TextSource = "ocr" if raw_source == "ocr" else "pdf"
        raw_font = data.get("font_size")
        raw_bold = data.get("is_bold")
        return cls(
            block_id=str(data["block_id"]),
            label=BlockLabel(str(data["label"])),
            text=str(data["text"]),
            docling_text=str(data["docling_text"]),
            marker=str(data["marker"]) if data.get("marker") is not None else None,
            spans=tuple(Span.from_dict(item) for item in data.get("spans", ())),
            font_size=float(raw_font) if raw_font is not None else None,
            is_bold=bool(raw_bold) if raw_bold is not None else None,
            text_source=text_source,
            agrees_with_docling=bool(data.get("agrees_with_docling", True)),
        )


@dataclass(frozen=True)
class TableCell:
    """One structured table cell preserving spans, geometry, and canonical PDF text."""

    row: int
    col: int
    row_span: int
    col_span: int
    is_col_header: bool
    is_row_header: bool
    bbox: BBox | None
    page: int
    text: str
    docling_text: str
    text_source: TextSource = "pdf"
    short_vs_docling: bool = False
    agrees_with_docling: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-ready mapping."""
        return {
            "row": self.row,
            "col": self.col,
            "row_span": self.row_span,
            "col_span": self.col_span,
            "is_col_header": self.is_col_header,
            "is_row_header": self.is_row_header,
            "bbox": self.bbox.to_dict() if self.bbox is not None else None,
            "page": self.page,
            "text": self.text,
            "docling_text": self.docling_text,
            "text_source": self.text_source,
            "short_vs_docling": self.short_vs_docling,
            "agrees_with_docling": self.agrees_with_docling,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TableCell":
        """Reconstruct a ``TableCell`` from ``to_dict()`` output."""
        raw_bbox = data.get("bbox")
        raw_source = str(data.get("text_source", "pdf"))
        text_source: TextSource = "ocr" if raw_source == "ocr" else "pdf"
        return cls(
            row=int(data["row"]),
            col=int(data["col"]),
            row_span=int(data["row_span"]),
            col_span=int(data["col_span"]),
            is_col_header=bool(data["is_col_header"]),
            is_row_header=bool(data["is_row_header"]),
            bbox=BBox.from_dict(raw_bbox) if raw_bbox is not None else None,
            page=int(data["page"]),
            text=str(data["text"]),
            docling_text=str(data["docling_text"]),
            text_source=text_source,
            short_vs_docling=bool(data.get("short_vs_docling", False)),
            agrees_with_docling=bool(data.get("agrees_with_docling", True)),
        )


@dataclass(frozen=True)
class TableBlock:
    """A structured table extracted from the PDF with cell-level spans and boxes."""

    table_id: str
    spans: tuple[Span, ...]
    caption: str | None = None
    cells: tuple[TableCell, ...] = ()

    @property
    def n_rows(self) -> int:
        """Total row count derived from cell row offsets and spans."""
        return max((cell.row + cell.row_span for cell in self.cells), default=0)

    @property
    def n_cols(self) -> int:
        """Total column count derived from cell column offsets and spans."""
        return max((cell.col + cell.col_span for cell in self.cells), default=0)

    @property
    def page_start(self) -> int:
        """Return the 1-based starting page of this table."""
        return min((span.page for span in self.spans), default=1)

    @property
    def page_end(self) -> int:
        """Return the 1-based ending page of this table."""
        return max((span.page for span in self.spans), default=1)

    def grid(
        self,
        *,
        span_placeholder: str | None = None,
    ) -> tuple[tuple[str | None, ...], ...]:
        """Return a 2D ``(n_rows x n_cols)`` view without duplicating spanned text.

        Convention:
        - Each cell's canonical ``text`` is placed once at its top-left anchor
          ``(cell.row, cell.col)``.
        - Every other position covered by that cell's ``row_span``/``col_span``
          receives ``span_placeholder`` (default ``None``).
        - Unassigned grid positions (no covering ``TableCell``) receive ``""``.
        """
        rows_count = self.n_rows
        cols_count = self.n_cols
        if rows_count == 0 or cols_count == 0:
            return ()

        matrix: list[list[str | None]] = [
            ["" for _ in range(cols_count)] for _ in range(rows_count)
        ]
        for cell in self.cells:
            r_end = min(rows_count, cell.row + max(1, cell.row_span))
            c_end = min(cols_count, cell.col + max(1, cell.col_span))
            for r_idx in range(max(0, cell.row), r_end):
                for c_idx in range(max(0, cell.col), c_end):
                    if r_idx == cell.row and c_idx == cell.col:
                        matrix[r_idx][c_idx] = cell.text
                    else:
                        matrix[r_idx][c_idx] = span_placeholder
        return tuple(tuple(row) for row in matrix)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-ready mapping."""
        return {
            "table_id": self.table_id,
            "spans": [span.to_dict() for span in self.spans],
            "caption": self.caption,
            "n_rows": self.n_rows,
            "n_cols": self.n_cols,
            "cells": [cell.to_dict() for cell in self.cells],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TableBlock":
        """Reconstruct a ``TableBlock`` from ``to_dict()`` output."""
        raw_caption = data.get("caption")
        return cls(
            table_id=str(data["table_id"]),
            spans=tuple(Span.from_dict(item) for item in data.get("spans", ())),
            caption=str(raw_caption) if raw_caption is not None else None,
            cells=tuple(TableCell.from_dict(item) for item in data.get("cells", ())),
        )


@dataclass(frozen=True)
class ParsedDocument:
    """Complete Docling-independent parse output for a single source PDF."""

    sha256: str
    page_count: int
    blocks: tuple[Block, ...]
    tables: tuple[TableBlock, ...]
    textless_pages: tuple[int, ...] = ()
    garbled_pages: tuple[int, ...] = ()
    device: str = "unknown"
    docling_version: str = "unknown"
    model_snapshots: dict[str, str] = field(default_factory=dict[str, str])
    cache_hit: bool = False
    docling_cache_hit: bool = False
    elapsed_s: float = 0.0
    quality: "QualityReport | None" = None

    def label_counts(self) -> dict[str, int]:
        """Return counts of blocks grouped by ``BlockLabel`` value."""
        counts: dict[str, int] = {}
        for block in self.blocks:
            key = block.label.value
            counts[key] = counts.get(key, 0) + 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        """Serialize the parsed document into a JSON-safe dictionary."""
        return {
            "sha256": self.sha256,
            "page_count": self.page_count,
            "device": self.device,
            "docling_version": self.docling_version,
            "model_snapshots": dict(self.model_snapshots),
            "cache_hit": self.cache_hit,
            "docling_cache_hit": self.docling_cache_hit,
            "elapsed_s": round(self.elapsed_s, 4),
            "textless_pages": list(self.textless_pages),
            "garbled_pages": list(self.garbled_pages),
            "block_counts": self.label_counts(),
            "blocks": [block.to_dict() for block in self.blocks],
            "tables": [table.to_dict() for table in self.tables],
            "quality": self.quality.to_dict() if self.quality is not None else None,
        }

    def to_json(self, *, indent: int = 2) -> str:
        """Render the parsed document as UTF-8 JSON for cache storage or ``--dump``."""
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ParsedDocument":
        """Reconstruct a ``ParsedDocument`` from ``to_dict()`` output."""
        from proviso.ingest.quality import QualityReport

        raw_quality = data.get("quality")
        raw_snapshots = data.get("model_snapshots")
        return cls(
            sha256=str(data["sha256"]),
            page_count=int(data["page_count"]),
            blocks=tuple(Block.from_dict(item) for item in data.get("blocks", ())),
            tables=tuple(TableBlock.from_dict(item) for item in data.get("tables", ())),
            textless_pages=tuple(int(p) for p in data.get("textless_pages", ())),
            garbled_pages=tuple(int(p) for p in data.get("garbled_pages", ())),
            device=str(data.get("device", "unknown")),
            docling_version=str(data.get("docling_version", "unknown")),
            model_snapshots={str(k): str(v) for k, v in dict(raw_snapshots).items()}
            if raw_snapshots is not None
            else {},
            cache_hit=bool(data.get("cache_hit", False)),
            docling_cache_hit=bool(data.get("docling_cache_hit", False)),
            elapsed_s=float(data.get("elapsed_s", 0.0)),
            quality=QualityReport.from_dict(raw_quality) if raw_quality is not None else None,
        )


@dataclass(frozen=True)
class _CandidateRegion:
    """One candidate region participating in exclusive per-page glyph ownership."""

    key: _RegionKey
    tier: int  # 0 = table cell (priority), 1 = body/text block span
    bbox_bl: BBox
    area: float
    order: int


def _bbox_area(bbox: BBox) -> float:
    return max(0.0, abs(bbox.right - bbox.left)) * max(0.0, abs(bbox.bottom - bbox.top))


def _page_dimensions(doc: "DoclingDocument") -> dict[int, tuple[float, float]]:
    dims: dict[int, tuple[float, float]] = {}
    for page_no, page_item in doc.pages.items():
        size = getattr(page_item, "size", None)
        if size is not None:
            dims[int(page_no)] = (float(size.width), float(size.height))
    return dims


def _raw_bbox_to_top_left(
    raw_bbox: Any,
    dims: tuple[float, float] | None,
) -> BBox:
    page_width: float | None = dims[0] if dims is not None else None
    page_height: float | None = dims[1] if dims is not None else None
    if page_height is not None and hasattr(raw_bbox, "to_top_left_origin"):
        tl = raw_bbox.to_top_left_origin(page_height)
        left_val = float(tl.l)
        top_val = float(tl.t)
        right_val = float(tl.r)
        bottom_val = float(tl.b)
    else:
        left_val = float(raw_bbox.l)
        right_val = float(raw_bbox.r)
        top_val = min(float(raw_bbox.t), float(raw_bbox.b))
        bottom_val = max(float(raw_bbox.t), float(raw_bbox.b))
    return BBox(
        left=left_val,
        top=top_val,
        right=right_val,
        bottom=bottom_val,
        page_width=page_width,
        page_height=page_height,
    )


def _extract_spans(
    prov_list: Sequence[Any],
    page_dims: dict[int, tuple[float, float]],
) -> tuple[Span, ...]:
    if not prov_list:
        return ()
    spans: list[Span] = []
    for prov in prov_list:
        page_no = int(prov.page_no)
        bbox = _raw_bbox_to_top_left(prov.bbox, page_dims.get(page_no))
        spans.append(Span(page=page_no, bbox=bbox))
    return tuple(spans)


def _map_label(raw_label: Any) -> BlockLabel:
    name = str(getattr(raw_label, "value", raw_label)).lower()
    if name in {"title", "section_header"}:
        return BlockLabel.HEADING
    if name in {"text", "paragraph"}:
        return BlockLabel.TEXT
    if name == "list_item":
        return BlockLabel.LIST_ITEM
    if name == "table":
        return BlockLabel.TABLE
    if name == "footnote":
        return BlockLabel.FOOTNOTE
    if name == "page_header":
        return BlockLabel.PAGE_HEADER
    if name == "page_footer":
        return BlockLabel.PAGE_FOOTER
    if name == "caption":
        return BlockLabel.CAPTION
    return BlockLabel.OTHER


def _join_span_texts(parts: Sequence[str]) -> str:
    """Join canonical texts across multi-page spans using the hyphen-join rule."""
    result = ""
    for piece in parts:
        chunk = piece.strip()
        if not chunk:
            continue
        if not result:
            result = chunk
        elif result.endswith("-"):
            result = f"{result}{chunk}"
        else:
            result = f"{result} {chunk}"
    return result


def _union_bboxes(boxes: Sequence[BBox]) -> BBox:
    first = boxes[0]
    return BBox(
        left=min(b.left for b in boxes),
        top=min(b.top for b in boxes),
        right=max(b.right for b in boxes),
        bottom=max(b.bottom for b in boxes),
        page_width=first.page_width,
        page_height=first.page_height,
    )


def _rich_cell_prov_bboxes(
    doc: "DoclingDocument",
    raw_cell: Any,
    page_no: int,
    page_dims: dict[int, tuple[float, float]],
) -> list[BBox]:
    """Collect any child provenance bboxes referenced by a ``RichTableCell``."""
    ref = getattr(raw_cell, "ref", None)
    if ref is None or not hasattr(ref, "resolve"):
        return []
    try:
        resolved = ref.resolve(doc)
    except Exception:
        return []
    boxes: list[BBox] = []
    for prov in getattr(resolved, "prov", ()) or ():
        if int(prov.page_no) == page_no and getattr(prov, "bbox", None) is not None:
            boxes.append(_raw_bbox_to_top_left(prov.bbox, page_dims.get(page_no)))
    return boxes


def _widen_cell_bbox(
    cell_bbox: BBox,
    *,
    rich_boxes: Sequence[BBox],
    peer_bboxes: Sequence[BBox],
    table_bbox: BBox | None,
) -> BBox:
    """Widen a table cell box safely without overlapping neighbouring cells.

    First unions ``cell_bbox`` with any ``RichTableCell`` provenance boxes, then
    expands each edge by up to ``CELL_WIDEN_PAD_PT`` clamped to the table box and
    halfway to any adjacent cell along that axis.
    """
    base = _union_bboxes([cell_bbox, *rich_boxes]) if rich_boxes else cell_bbox
    new_left = base.left - CELL_WIDEN_PAD_PT
    new_right = base.right + CELL_WIDEN_PAD_PT
    new_top = base.top - CELL_WIDEN_PAD_PT
    new_bottom = base.bottom + CELL_WIDEN_PAD_PT

    if table_bbox is not None:
        new_left = max(new_left, table_bbox.left)
        new_right = min(new_right, table_bbox.right)
        new_top = max(new_top, table_bbox.top)
        new_bottom = min(new_bottom, table_bbox.bottom)

    for peer in peer_bboxes:
        if peer is cell_bbox:
            continue
        # Horizontal neighbours sharing vertical overlap
        if peer.bottom > base.top and peer.top < base.bottom:
            if peer.right <= base.left:
                new_left = max(new_left, (peer.right + base.left) / 2.0)
            elif peer.left >= base.right:
                new_right = min(new_right, (base.right + peer.left) / 2.0)
        # Vertical neighbours sharing horizontal overlap
        if peer.right > base.left and peer.left < base.right:
            if peer.bottom <= base.top:
                new_top = max(new_top, (peer.bottom + base.top) / 2.0)
            elif peer.top >= base.bottom:
                new_bottom = min(new_bottom, (base.bottom + peer.top) / 2.0)

    return BBox(
        left=min(new_left, base.left),
        top=min(new_top, base.top),
        right=max(new_right, base.right),
        bottom=max(new_bottom, base.bottom),
        page_width=base.page_width,
        page_height=base.page_height,
    )


def _assign_page_glyphs(
    glyphs: Sequence["Glyph"],
    candidates: Sequence[_CandidateRegion],
) -> tuple[dict[_RegionKey, list["Glyph"]], set[_RegionKey], set[int]]:
    """Assign each page glyph exclusively to at most one region.

    Priority order:
    1. Table cells (``tier == 0``) before body blocks (``tier == 1``).
    2. Strict containment inside the unexpanded box before ``BOX_TOL_PT`` border hits.
    3. Smallest box area (so nested CIS cells claim their own glyphs).
    4. Reading order as a deterministic tie-breaker.

    Returns ``(assigned_by_region, had_visible_glyphs, owned_glyph_indices)``.
    """
    from proviso.ingest.textlayer import BOX_TOL_PT, MIN_GLYPH_EM, map_glyph_char

    assigned: dict[_RegionKey, list[Glyph]] = defaultdict(list)
    had_visible: set[_RegionKey] = set()
    owned: set[int] = set()
    if not glyphs or not candidates:
        return assigned, had_visible, owned

    unpacked: list[
        tuple[float, float, float, float, float, float, float, float, int, float, int, _RegionKey]
    ] = []
    for region in candidates:
        b = region.bbox_bl
        x0 = min(b.left, b.right)
        x1 = max(b.left, b.right)
        y0 = min(b.bottom, b.top)
        y1 = max(b.bottom, b.top)
        unpacked.append(
            (
                x0,
                x1,
                y0,
                y1,
                x0 - BOX_TOL_PT,
                x1 + BOX_TOL_PT,
                y0 - BOX_TOL_PT,
                y1 + BOX_TOL_PT,
                region.tier,
                region.area,
                region.order,
                region.key,
            )
        )

    for glyph in glyphs:
        if glyph.generated or glyph.em < MIN_GLYPH_EM:
            continue
        cx, cy = glyph.tight_center
        is_visible = map_glyph_char(glyph.codepoint) is not None
        best_rank: tuple[int, int, float, int] | None = None
        best_key: _RegionKey | None = None

        for x0, x1, y0, y1, x0_t, x1_t, y0_t, y1_t, tier, area, order, key in unpacked:
            if not (x0_t <= cx <= x1_t and y0_t <= cy <= y1_t):
                continue
            if is_visible:
                had_visible.add(key)
            strict_rank = 0 if (x0 <= cx <= x1 and y0 <= cy <= y1) else 1
            rank = (tier, strict_rank, area, order)
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best_key = key

        if best_key is not None:
            assigned[best_key].append(glyph)
            owned.add(glyph.index)

    return assigned, had_visible, owned


def _select_unowned_glyphs(
    glyphs: Sequence["Glyph"],
    bbox_bl: BBox,
    owned_indices: set[int],
) -> list["Glyph"]:
    """Return unowned PDF glyphs whose tight centre lies inside *bbox_bl* ± ``BOX_TOL_PT``."""
    from proviso.ingest.textlayer import BOX_TOL_PT, MIN_GLYPH_EM

    x_min = min(bbox_bl.left, bbox_bl.right) - BOX_TOL_PT
    x_max = max(bbox_bl.left, bbox_bl.right) + BOX_TOL_PT
    y_min = min(bbox_bl.bottom, bbox_bl.top) - BOX_TOL_PT
    y_max = max(bbox_bl.bottom, bbox_bl.top) + BOX_TOL_PT

    extras: list[Glyph] = []
    for glyph in glyphs:
        if glyph.index in owned_indices or glyph.generated or glyph.em < MIN_GLYPH_EM:
            continue
        cx, cy = glyph.tight_center
        if x_min <= cx <= x_max and y_min <= cy <= y_max:
            extras.append(glyph)
    return extras


def _extract_table_cells(
    doc: "DoclingDocument",
    *,
    item_idx: int,
    raw_cells: Sequence[Any],
    parsed_bboxes: Sequence[BBox | None],
    table_spans: tuple[Span, ...],
    page_dims: dict[int, tuple[float, float]],
    page_glyphs_by_page: Mapping[int, Sequence["Glyph"]] | None,
    assigned_by_region: Mapping[_RegionKey, Sequence["Glyph"]],
    had_visible_glyphs: set[_RegionKey],
    owned_by_page: Mapping[int, set[int]],
    fallback_pages: frozenset[int],
) -> tuple[TableCell, ...]:
    from proviso.ingest.textlayer import (
        agrees_with_docling,
        assemble_glyphs,
        fold_for_agreement,
    )

    if not raw_cells:
        return ()

    table_page = table_spans[0].page if table_spans else 1
    table_bbox = table_spans[0].bbox if table_spans else None
    peer_bboxes: list[BBox] = [b for b in parsed_bboxes if b is not None]
    glyphs_on_page = (
        page_glyphs_by_page.get(table_page) if page_glyphs_by_page is not None else None
    )
    owned_on_page = owned_by_page.get(table_page)

    cells: list[TableCell] = []
    for cell_idx, (raw_cell, cell_bbox) in enumerate(zip(raw_cells, parsed_bboxes, strict=True)):
        r0 = max(0, int(raw_cell.start_row_offset_idx))
        r1 = max(r0 + 1, int(raw_cell.end_row_offset_idx))
        c0 = max(0, int(raw_cell.start_col_offset_idx))
        c1 = max(c0 + 1, int(raw_cell.end_col_offset_idx))
        docling_text = str(getattr(raw_cell, "text", "")).strip()
        is_col_header = bool(getattr(raw_cell, "column_header", False))
        is_row_header = bool(getattr(raw_cell, "row_header", False))

        if table_page in fallback_pages or glyphs_on_page is None or cell_bbox is None:
            cells.append(
                TableCell(
                    row=r0,
                    col=c0,
                    row_span=r1 - r0,
                    col_span=c1 - c0,
                    is_col_header=is_col_header,
                    is_row_header=is_row_header,
                    bbox=cell_bbox,
                    page=table_page,
                    text=docling_text,
                    docling_text=docling_text,
                    text_source="ocr",
                    short_vs_docling=False,
                    agrees_with_docling=True,
                )
            )
            continue

        region_key: _RegionKey = ("cell", item_idx, cell_idx)
        assigned = assigned_by_region.get(region_key, ())
        had_glyphs = region_key in had_visible_glyphs

        if not assigned and not had_glyphs:
            cells.append(
                TableCell(
                    row=r0,
                    col=c0,
                    row_span=r1 - r0,
                    col_span=c1 - c0,
                    is_col_header=is_col_header,
                    is_row_header=is_row_header,
                    bbox=cell_bbox,
                    page=table_page,
                    text=docling_text,
                    docling_text=docling_text,
                    text_source="ocr",
                    short_vs_docling=False,
                    agrees_with_docling=True,
                )
            )
            continue

        region = assemble_glyphs(assigned, fallback_text="")
        docling_non_ws = len(fold_for_agreement(docling_text))
        pdf_non_ws = len(fold_for_agreement(region.text))
        final_bbox = cell_bbox
        short_vs_docling = False

        if pdf_non_ws < docling_non_ws and owned_on_page is not None:
            rich_boxes = _rich_cell_prov_bboxes(doc, raw_cell, table_page, page_dims)
            widened_bbox = _widen_cell_bbox(
                cell_bbox,
                rich_boxes=rich_boxes,
                peer_bboxes=peer_bboxes,
                table_bbox=table_bbox,
            )
            extra_unowned = _select_unowned_glyphs(
                glyphs_on_page,
                widened_bbox.to_bottom_left(),
                owned_on_page,
            )
            if extra_unowned:
                combined = sorted([*assigned, *extra_unowned], key=lambda g: g.index)
                widened_region = assemble_glyphs(combined, fallback_text="")
                widened_non_ws = len(fold_for_agreement(widened_region.text))
                if widened_region.text_source == "pdf" and widened_non_ws > pdf_non_ws:
                    region = widened_region
                    final_bbox = widened_bbox
                    pdf_non_ws = widened_non_ws
                    owned_on_page.update(g.index for g in extra_unowned)

            short_vs_docling = pdf_non_ws < docling_non_ws

        cells.append(
            TableCell(
                row=r0,
                col=c0,
                row_span=r1 - r0,
                col_span=c1 - c0,
                is_col_header=is_col_header,
                is_row_header=is_row_header,
                bbox=final_bbox,
                page=table_page,
                text=region.text,
                docling_text=docling_text,
                text_source="pdf",
                short_vs_docling=short_vs_docling,
                agrees_with_docling=agrees_with_docling(region.text, docling_text),
            )
        )

    return tuple(cells)


def _resolve_block_text(
    *,
    item_idx: int,
    spans: tuple[Span, ...],
    docling_text: str,
    page_glyphs_by_page: Mapping[int, Sequence["Glyph"]] | None,
    assigned_by_region: Mapping[_RegionKey, Sequence["Glyph"]],
    had_visible_glyphs: set[_RegionKey],
    fallback_pages: frozenset[int],
) -> tuple[str, float | None, bool | None, TextSource, bool]:
    from proviso.ingest.textlayer import agrees_with_docling, assemble_glyphs

    if page_glyphs_by_page is None or not spans:
        return docling_text, None, None, "ocr", True

    if any(span.page in fallback_pages for span in spans):
        return docling_text, None, None, "ocr", True

    span_texts: list[str] = []
    font_sizes: list[float] = []
    bold_votes: list[bool] = []
    total_chars = 0
    any_span_had_glyphs = False

    for span_idx, span in enumerate(spans):
        if span.page not in page_glyphs_by_page:
            continue
        region_key: _RegionKey = ("block", item_idx, span_idx)
        if region_key in had_visible_glyphs:
            any_span_had_glyphs = True
        assigned = assigned_by_region.get(region_key, ())
        if not assigned:
            continue
        region = assemble_glyphs(assigned, fallback_text="")
        if region.text_source == "pdf" and region.n_chars > 0:
            span_texts.append(region.text)
            total_chars += region.n_chars
            if region.font_size is not None:
                font_sizes.append(region.font_size)
            if region.is_bold is not None:
                bold_votes.append(region.is_bold)

    if total_chars == 0:
        if any_span_had_glyphs:
            return "", None, None, "pdf", agrees_with_docling("", docling_text)
        return docling_text, None, None, "ocr", True

    canonical = _join_span_texts(span_texts)
    font_size = round(statistics.median(font_sizes), 2) if font_sizes else None
    is_bold: bool | None = None
    if bold_votes:
        is_bold = sum(1 for flag in bold_votes if flag) * 2 >= len(bold_votes)
    return canonical, font_size, is_bold, "pdf", agrees_with_docling(canonical, docling_text)


def from_docling(
    doc: "DoclingDocument",
    *,
    sha256: str,
    page_glyphs_by_page: Mapping[int, Sequence["Glyph"]] | None = None,
    textless_pages: Sequence[int] = (),
    garbled_pages: Sequence[int] = (),
    device: str = "unknown",
    docling_version: str = "unknown",
    model_snapshots: Mapping[str, str] | None = None,
    cache_hit: bool = False,
    docling_cache_hit: bool = False,
    elapsed_s: float = 0.0,
) -> ParsedDocument:
    """Convert a ``DoclingDocument`` into Proviso's ``ParsedDocument``.

    Preserves reading order, all multi-page ``prov`` spans, ``ListItem.marker``,
    font typography, and structured ``TableCell`` grids. Each PDF glyph on a
    page is assigned exclusively to at most one region (the smallest-area table
    cell containing its centre, otherwise the smallest-area body block), and
    cell widening only claims unowned glyphs. Regions with zero PDF glyphs (or
    on textless/garbled pages) fall back to Docling's text with
    ``text_source="ocr"``.
    """
    from docling_core.types.doc.common.content_layer import ContentLayer
    from docling_core.types.doc.items.node import DocItem
    from docling_core.types.doc.items.table.table import TableItem
    from docling_core.types.doc.items.text import ListItem, SectionHeaderItem, TextItem

    page_dims = _page_dimensions(doc)
    fallback_pages = frozenset(textless_pages) | frozenset(garbled_pages)
    max_page = len(doc.pages)

    layers = {ContentLayer.BODY, ContentLayer.FURNITURE}
    collected: list[tuple[DocItem, tuple[Span, ...], BlockLabel]] = []
    for item, _tree_level in doc.iterate_items(
        with_groups=False,
        included_content_layers=layers,
    ):
        if not isinstance(item, DocItem):
            continue
        spans = _extract_spans(item.prov, page_dims)
        if spans:
            max_page = max(max_page, max(s.page for s in spans))
        collected.append((item, spans, _map_label(item.label)))

    # Pass 1: register all table cell and body-block spans for exclusive glyph ownership.
    # A table's outer region is never registered so it cannot re-emit glyphs owned by cells.
    candidates_by_page: dict[int, list[_CandidateRegion]] = defaultdict(list)
    table_cells_meta: dict[int, tuple[list[Any], list[BBox | None]]] = {}
    order = 0

    for item_idx, (item, spans, _label) in enumerate(collected):
        if isinstance(item, TableItem):
            data = getattr(item, "data", None)
            raw_cells: list[Any] = (
                list(getattr(data, "table_cells", []) or []) if data is not None else []
            )
            table_page = spans[0].page if spans else 1
            dims = page_dims.get(table_page)
            parsed_bboxes: list[BBox | None] = []
            for cell_idx, raw_cell in enumerate(raw_cells):
                raw_box = getattr(raw_cell, "bbox", None)
                cell_bbox = _raw_bbox_to_top_left(raw_box, dims) if raw_box is not None else None
                parsed_bboxes.append(cell_bbox)
                if cell_bbox is not None:
                    candidates_by_page[table_page].append(
                        _CandidateRegion(
                            key=("cell", item_idx, cell_idx),
                            tier=0,
                            bbox_bl=cell_bbox.to_bottom_left(),
                            area=_bbox_area(cell_bbox),
                            order=order,
                        )
                    )
                    order += 1
            table_cells_meta[item_idx] = (raw_cells, parsed_bboxes)
        elif isinstance(item, (ListItem, SectionHeaderItem, TextItem)):
            for span_idx, span in enumerate(spans):
                candidates_by_page[span.page].append(
                    _CandidateRegion(
                        key=("block", item_idx, span_idx),
                        tier=1,
                        bbox_bl=span.bbox.to_bottom_left(),
                        area=_bbox_area(span.bbox),
                        order=order,
                    )
                )
                order += 1

    assigned_by_region: dict[_RegionKey, list[Glyph]] = {}
    had_visible_glyphs: set[_RegionKey] = set()
    owned_by_page: dict[int, set[int]] = {}
    if page_glyphs_by_page is not None:
        for page_no, glyphs in page_glyphs_by_page.items():
            if page_no in fallback_pages:
                continue
            page_assigned, page_had_visible, page_owned = _assign_page_glyphs(
                glyphs,
                candidates_by_page.get(page_no, ()),
            )
            assigned_by_region.update(page_assigned)
            had_visible_glyphs.update(page_had_visible)
            owned_by_page[page_no] = page_owned

    # Pass 2: assemble blocks and tables in reading order from exclusively owned glyphs.
    blocks: list[Block] = []
    tables: list[TableBlock] = []

    for item_idx, (item, spans, label) in enumerate(collected):
        if isinstance(item, TableItem):
            table_id = f"t{len(tables):04d}"
            raw_cells, parsed_bboxes = table_cells_meta.get(item_idx, ([], []))
            cells = _extract_table_cells(
                doc,
                item_idx=item_idx,
                raw_cells=raw_cells,
                parsed_bboxes=parsed_bboxes,
                table_spans=spans,
                page_dims=page_dims,
                page_glyphs_by_page=page_glyphs_by_page,
                assigned_by_region=assigned_by_region,
                had_visible_glyphs=had_visible_glyphs,
                owned_by_page=owned_by_page,
                fallback_pages=fallback_pages,
            )
            caption_raw = item.caption_text(doc) if hasattr(item, "caption_text") else ""
            caption = caption_raw.strip() or None
            table_block = TableBlock(
                table_id=table_id,
                spans=spans,
                caption=caption,
                cells=cells,
            )
            tables.append(table_block)
            summary = (
                caption
                if caption is not None
                else f"[Table {table_id}: {table_block.n_rows}x{table_block.n_cols}]"
            )
            blocks.append(
                Block(
                    block_id=f"b{len(blocks):05d}",
                    label=BlockLabel.TABLE,
                    text=summary,
                    docling_text=summary,
                    marker=None,
                    spans=spans,
                    font_size=None,
                    is_bold=None,
                    text_source="pdf",
                    agrees_with_docling=True,
                )
            )
            continue

        if isinstance(item, ListItem):
            raw_marker = getattr(item, "marker", "") or ""
            marker = raw_marker.strip() or None
            orig_text = str(getattr(item, "orig", "") or "").strip()
            if orig_text:
                docling_text = orig_text
            elif marker is not None:
                docling_text = f"{marker} {item.text}".strip()
            else:
                docling_text = item.text

            canonical, font_size, is_bold, text_source, agrees = _resolve_block_text(
                item_idx=item_idx,
                spans=spans,
                docling_text=docling_text,
                page_glyphs_by_page=page_glyphs_by_page,
                assigned_by_region=assigned_by_region,
                had_visible_glyphs=had_visible_glyphs,
                fallback_pages=fallback_pages,
            )
            blocks.append(
                Block(
                    block_id=f"b{len(blocks):05d}",
                    label=BlockLabel.LIST_ITEM,
                    text=canonical,
                    docling_text=docling_text,
                    marker=marker,
                    spans=spans,
                    font_size=font_size,
                    is_bold=is_bold,
                    text_source=text_source,
                    agrees_with_docling=agrees,
                )
            )
            continue

        if isinstance(item, SectionHeaderItem):
            docling_text = item.text
            canonical, font_size, is_bold, text_source, agrees = _resolve_block_text(
                item_idx=item_idx,
                spans=spans,
                docling_text=docling_text,
                page_glyphs_by_page=page_glyphs_by_page,
                assigned_by_region=assigned_by_region,
                had_visible_glyphs=had_visible_glyphs,
                fallback_pages=fallback_pages,
            )
            blocks.append(
                Block(
                    block_id=f"b{len(blocks):05d}",
                    label=BlockLabel.HEADING,
                    text=canonical,
                    docling_text=docling_text,
                    marker=None,
                    spans=spans,
                    font_size=font_size,
                    is_bold=is_bold,
                    text_source=text_source,
                    agrees_with_docling=agrees,
                )
            )
            continue

        if isinstance(item, TextItem):
            docling_text = item.text
            canonical, font_size, is_bold, text_source, agrees = _resolve_block_text(
                item_idx=item_idx,
                spans=spans,
                docling_text=docling_text,
                page_glyphs_by_page=page_glyphs_by_page,
                assigned_by_region=assigned_by_region,
                had_visible_glyphs=had_visible_glyphs,
                fallback_pages=fallback_pages,
            )
            blocks.append(
                Block(
                    block_id=f"b{len(blocks):05d}",
                    label=label,
                    text=canonical,
                    docling_text=docling_text,
                    marker=None,
                    spans=spans,
                    font_size=font_size,
                    is_bold=is_bold,
                    text_source=text_source,
                    agrees_with_docling=agrees,
                )
            )

    page_count = max(max_page, 1 if (blocks or tables) else 0)
    return ParsedDocument(
        sha256=sha256,
        page_count=page_count,
        blocks=tuple(blocks),
        tables=tuple(tables),
        textless_pages=tuple(sorted(set(textless_pages))),
        garbled_pages=tuple(sorted(set(garbled_pages))),
        device=device,
        docling_version=docling_version,
        model_snapshots=dict(model_snapshots) if model_snapshots else {},
        cache_hit=cache_hit,
        docling_cache_hit=docling_cache_hit,
        elapsed_s=elapsed_s,
    )
