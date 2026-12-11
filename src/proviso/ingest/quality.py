"""Label-free per-document and per-page parse quality telemetry.

Reported in ``proviso ingest parse`` and persisted in ``ingestion_run.counts``.
Thresholds are reported (never enforced) in M1.2a; enforcement and fallback
routing arrive in M1.2b (draft 06b).
"""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from proviso.ingest.blocks import BBox, BlockLabel, ParsedDocument
from proviso.ingest.normalize import FurnitureReport, detect_repeated_furniture_block_ids
from proviso.ingest.preflight import PreflightReport
from proviso.ingest.textlayer import BOX_TOL_PT, MIN_GLYPH_EM, Glyph, map_glyph_char

DOC_COVERAGE_WARN_THRESHOLD: float = 0.995
PAGE_COVERAGE_WARN_THRESHOLD: float = 0.98


@dataclass(frozen=True)
class StageTimings:
    """Wall-clock seconds spent in each M1.2a parse stage."""

    preflight_s: float
    docling_s: float
    textlayer_s: float
    furniture_s: float
    total_s: float

    def to_dict(self) -> dict[str, float]:
        """Serialize stage timings rounded to 4 decimal places."""
        return {
            "preflight_s": round(self.preflight_s, 4),
            "docling_s": round(self.docling_s, 4),
            "textlayer_s": round(self.textlayer_s, 4),
            "furniture_s": round(self.furniture_s, 4),
            "total_s": round(self.total_s, 4),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StageTimings":
        """Reconstruct ``StageTimings`` from ``to_dict()`` output."""
        return cls(
            preflight_s=float(data.get("preflight_s", 0.0)),
            docling_s=float(data.get("docling_s", 0.0)),
            textlayer_s=float(data.get("textlayer_s", 0.0)),
            furniture_s=float(data.get("furniture_s", 0.0)),
            total_s=float(data.get("total_s", 0.0)),
        )


@dataclass(frozen=True)
class PageQuality:
    """Label-free quality metrics for one 1-based page."""

    page: int
    pdf_non_furniture_chars: int
    covered_pdf_chars: int
    non_furniture_coverage: float | None
    pdf_region_canonical_chars: int
    untraceable_chars: int
    insertion_rate: float
    regions_total: int
    regions_agreeing: int
    agrees_with_docling_share: float | None
    n_control: int
    n_private_use: int
    n_map_errors: int
    textless: bool
    garbled: bool
    ocr_regions: int
    multi_claimed_chars: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize per-page metrics to JSON-ready types."""
        return {
            "page": self.page,
            "pdf_non_furniture_chars": self.pdf_non_furniture_chars,
            "covered_pdf_chars": self.covered_pdf_chars,
            "non_furniture_coverage": round(self.non_furniture_coverage, 6)
            if self.non_furniture_coverage is not None
            else None,
            "pdf_region_canonical_chars": self.pdf_region_canonical_chars,
            "untraceable_chars": self.untraceable_chars,
            "insertion_rate": round(self.insertion_rate, 6),
            "multi_claimed_chars": self.multi_claimed_chars,
            "regions_total": self.regions_total,
            "regions_agreeing": self.regions_agreeing,
            "agrees_with_docling_share": round(self.agrees_with_docling_share, 6)
            if self.agrees_with_docling_share is not None
            else None,
            "n_control": self.n_control,
            "n_private_use": self.n_private_use,
            "n_map_errors": self.n_map_errors,
            "textless": self.textless,
            "garbled": self.garbled,
            "ocr_regions": self.ocr_regions,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PageQuality":
        """Reconstruct ``PageQuality`` from ``to_dict()`` output."""
        raw_cov = data.get("non_furniture_coverage")
        raw_agree = data.get("agrees_with_docling_share")
        return cls(
            page=int(data["page"]),
            pdf_non_furniture_chars=int(data["pdf_non_furniture_chars"]),
            covered_pdf_chars=int(data["covered_pdf_chars"]),
            non_furniture_coverage=float(raw_cov) if raw_cov is not None else None,
            pdf_region_canonical_chars=int(data["pdf_region_canonical_chars"]),
            untraceable_chars=int(data["untraceable_chars"]),
            insertion_rate=float(data["insertion_rate"]),
            regions_total=int(data["regions_total"]),
            regions_agreeing=int(data["regions_agreeing"]),
            agrees_with_docling_share=float(raw_agree) if raw_agree is not None else None,
            n_control=int(data["n_control"]),
            n_private_use=int(data["n_private_use"]),
            n_map_errors=int(data["n_map_errors"]),
            textless=bool(data["textless"]),
            garbled=bool(data["garbled"]),
            ocr_regions=int(data["ocr_regions"]),
            multi_claimed_chars=int(data.get("multi_claimed_chars", 0)),
        )


@dataclass(frozen=True)
class QualityReport:
    """Document-wide plus per-page label-free parse quality telemetry."""

    non_furniture_coverage: float | None
    pdf_non_furniture_chars: int
    covered_pdf_chars: int
    insertion_rate: float
    untraceable_chars: int
    agrees_with_docling_share: float | None
    n_control: int
    n_private_use: int
    n_map_errors: int
    furniture_removed_total: int
    furniture_by_reason: dict[str, int]
    furniture_samples: tuple[str, ...]
    furniture_leak_blocks: int
    furniture_leak_pct: float
    textless_pages: tuple[int, ...]
    garbled_pages: tuple[int, ...]
    ocr_regions: int
    blocks_by_label: dict[str, int]
    tables: int
    table_cells: int
    short_cells_vs_docling: int
    timings: StageTimings
    multi_claimed_chars: int = 0
    pages: tuple[PageQuality, ...] = ()
    model_snapshots: dict[str, str] = field(default_factory=dict[str, str])

    def low_coverage_pages(
        self,
        *,
        threshold: float = PAGE_COVERAGE_WARN_THRESHOLD,
    ) -> tuple[PageQuality, ...]:
        """Return pages whose non-furniture coverage falls below *threshold*."""
        return tuple(
            page
            for page in self.pages
            if page.non_furniture_coverage is not None and page.non_furniture_coverage < threshold
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full quality report for ``ingestion_run.counts`` and ``--dump``."""
        return {
            "non_furniture_coverage": round(self.non_furniture_coverage, 6)
            if self.non_furniture_coverage is not None
            else None,
            "pdf_non_furniture_chars": self.pdf_non_furniture_chars,
            "covered_pdf_chars": self.covered_pdf_chars,
            "insertion_rate": round(self.insertion_rate, 6),
            "untraceable_chars": self.untraceable_chars,
            "multi_claimed_chars": self.multi_claimed_chars,
            "agrees_with_docling_share": round(self.agrees_with_docling_share, 6)
            if self.agrees_with_docling_share is not None
            else None,
            "n_control": self.n_control,
            "n_private_use": self.n_private_use,
            "n_map_errors": self.n_map_errors,
            "furniture_removed_total": self.furniture_removed_total,
            "furniture_by_reason": dict(self.furniture_by_reason),
            "furniture_samples": list(self.furniture_samples),
            "furniture_leak_blocks": self.furniture_leak_blocks,
            "furniture_leak_pct": round(self.furniture_leak_pct, 4),
            "textless_pages": list(self.textless_pages),
            "garbled_pages": list(self.garbled_pages),
            "ocr_regions": self.ocr_regions,
            "blocks_by_label": dict(self.blocks_by_label),
            "tables": self.tables,
            "table_cells": self.table_cells,
            "short_cells_vs_docling": self.short_cells_vs_docling,
            "timings": self.timings.to_dict(),
            "model_snapshots": dict(self.model_snapshots),
            "pages": [page.to_dict() for page in self.pages],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "QualityReport":
        """Reconstruct ``QualityReport`` from ``to_dict()`` output."""
        raw_cov = data.get("non_furniture_coverage")
        raw_agree = data.get("agrees_with_docling_share")
        raw_snapshots = data.get("model_snapshots")
        return cls(
            non_furniture_coverage=float(raw_cov) if raw_cov is not None else None,
            pdf_non_furniture_chars=int(data["pdf_non_furniture_chars"]),
            covered_pdf_chars=int(data["covered_pdf_chars"]),
            insertion_rate=float(data["insertion_rate"]),
            untraceable_chars=int(data["untraceable_chars"]),
            agrees_with_docling_share=float(raw_agree) if raw_agree is not None else None,
            n_control=int(data["n_control"]),
            n_private_use=int(data["n_private_use"]),
            n_map_errors=int(data["n_map_errors"]),
            furniture_removed_total=int(data["furniture_removed_total"]),
            furniture_by_reason={
                str(k): int(v) for k, v in dict(data.get("furniture_by_reason", {})).items()
            },
            furniture_samples=tuple(str(s) for s in data.get("furniture_samples", ())),
            furniture_leak_blocks=int(data["furniture_leak_blocks"]),
            furniture_leak_pct=float(data["furniture_leak_pct"]),
            textless_pages=tuple(int(p) for p in data.get("textless_pages", ())),
            garbled_pages=tuple(int(p) for p in data.get("garbled_pages", ())),
            ocr_regions=int(data["ocr_regions"]),
            blocks_by_label={
                str(k): int(v) for k, v in dict(data.get("blocks_by_label", {})).items()
            },
            tables=int(data["tables"]),
            table_cells=int(data["table_cells"]),
            short_cells_vs_docling=int(data["short_cells_vs_docling"]),
            timings=StageTimings.from_dict(data.get("timings", {})),
            multi_claimed_chars=int(data.get("multi_claimed_chars", 0)),
            pages=tuple(PageQuality.from_dict(p) for p in data.get("pages", ())),
            model_snapshots={str(k): str(v) for k, v in dict(raw_snapshots).items()}
            if raw_snapshots is not None
            else {},
        )


def _count_boxes_containing(cx: float, cy: float, boxes_bl: Sequence[BBox]) -> int:
    hits = 0
    for box in boxes_bl:
        x_min = min(box.left, box.right) - BOX_TOL_PT
        x_max = max(box.left, box.right) + BOX_TOL_PT
        y_min = min(box.bottom, box.top) - BOX_TOL_PT
        y_max = max(box.bottom, box.top) + BOX_TOL_PT
        if x_min <= cx <= x_max and y_min <= cy <= y_max:
            hits += 1
    return hits


def _point_in_any_box(cx: float, cy: float, boxes_bl: Sequence[BBox]) -> bool:
    return _count_boxes_containing(cx, cy, boxes_bl) > 0


def _non_ws_counter(text: str) -> Counter[str]:
    return Counter(ch for ch in text if not ch.isspace())


def compute_quality_report(
    cleaned_doc: ParsedDocument,
    *,
    page_glyphs_by_page: Mapping[int, Sequence[Glyph]],
    preflight: PreflightReport,
    furniture_report: FurnitureReport,
    timings: StageTimings,
) -> QualityReport:
    """Compute document-wide and per-page ``QualityReport`` metrics."""
    kept_boxes_by_page: dict[int, list[BBox]] = defaultdict(list)
    furniture_boxes_by_page: dict[int, list[BBox]] = defaultdict(list)
    regions_total_by_page: dict[int, int] = defaultdict(int)
    regions_agree_by_page: dict[int, int] = defaultdict(int)
    ocr_regions_by_page: dict[int, int] = defaultdict(int)
    canon_counter_by_page: dict[int, Counter[str]] = defaultdict(Counter)
    doc_canon_counter: Counter[str] = Counter()

    for span in furniture_report.removed_spans:
        furniture_boxes_by_page[span.page].append(span.bbox.to_bottom_left())

    for block in cleaned_doc.blocks:
        if block.label == BlockLabel.TABLE:
            continue
        for span in block.spans:
            kept_boxes_by_page[span.page].append(span.bbox.to_bottom_left())

        primary_page = block.page
        regions_total_by_page[primary_page] += 1
        if block.agrees_with_docling:
            regions_agree_by_page[primary_page] += 1
        if block.text_source == "ocr":
            ocr_regions_by_page[primary_page] += 1
        else:
            chars = _non_ws_counter(block.text)
            doc_canon_counter.update(chars)
            if len({span.page for span in block.spans}) <= 1:
                canon_counter_by_page[primary_page].update(chars)

    total_table_cells = 0
    short_cells_vs_docling = 0
    for table in cleaned_doc.tables:
        if table.cells:
            for cell in table.cells:
                total_table_cells += 1
                if cell.short_vs_docling:
                    short_cells_vs_docling += 1
                if cell.bbox is not None:
                    kept_boxes_by_page[cell.page].append(cell.bbox.to_bottom_left())
                regions_total_by_page[cell.page] += 1
                if cell.agrees_with_docling:
                    regions_agree_by_page[cell.page] += 1
                if cell.text_source == "ocr":
                    ocr_regions_by_page[cell.page] += 1
                else:
                    chars = _non_ws_counter(cell.text)
                    doc_canon_counter.update(chars)
                    canon_counter_by_page[cell.page].update(chars)
        else:
            for span in table.spans:
                kept_boxes_by_page[span.page].append(span.bbox.to_bottom_left())

    preflight_by_page = {pf.page: pf for pf in preflight.pages}
    max_page = max(
        cleaned_doc.page_count,
        max(page_glyphs_by_page.keys(), default=0),
        max(preflight_by_page.keys(), default=0),
    )

    page_reports: list[PageQuality] = []
    doc_pdf_counter: Counter[str] = Counter()
    total_eligible = 0
    total_covered = 0
    total_multi_claimed = 0
    total_regions = 0
    total_agreeing = 0
    total_ocr_regions = 0
    total_control = 0
    total_pua = 0
    total_map_errors = 0

    for page_no in range(1, max_page + 1):
        glyphs = page_glyphs_by_page.get(page_no, ())
        kept_boxes = kept_boxes_by_page.get(page_no, ())
        furn_boxes = furniture_boxes_by_page.get(page_no, ())

        page_pdf_counter: Counter[str] = Counter()
        eligible = 0
        covered = 0
        multi_claimed = 0

        for glyph in glyphs:
            if glyph.generated or glyph.em < MIN_GLYPH_EM:
                continue
            mapped = map_glyph_char(glyph.codepoint)
            if mapped is None:
                continue
            page_pdf_counter[mapped] += 1
            doc_pdf_counter[mapped] += 1

            cx, cy = glyph.tight_center
            kept_hits = _count_boxes_containing(cx, cy, kept_boxes)
            if kept_hits > 1:
                multi_claimed += 1
            if kept_hits >= 1:
                eligible += 1
                covered += 1
            elif not _point_in_any_box(cx, cy, furn_boxes):
                eligible += 1

        page_cov = (covered / eligible) if eligible > 0 else None
        page_canon = canon_counter_by_page.get(page_no, Counter())
        page_canon_total = sum(page_canon.values())
        page_untraceable = sum((page_canon - page_pdf_counter).values())
        page_ins_rate = (page_untraceable / page_canon_total) if page_canon_total > 0 else 0.0

        p_regions = regions_total_by_page.get(page_no, 0)
        p_agree = regions_agree_by_page.get(page_no, 0)
        p_agree_share = (p_agree / p_regions) if p_regions > 0 else None
        p_ocr = ocr_regions_by_page.get(page_no, 0)

        pf = preflight_by_page.get(page_no)
        p_ctrl = pf.n_control if pf is not None else 0
        p_pua = pf.n_private_use if pf is not None else 0
        p_map = pf.n_map_errors if pf is not None else 0
        p_textless = pf.textless if pf is not None else False
        p_garbled = pf.garbled if pf is not None else False

        total_eligible += eligible
        total_covered += covered
        total_multi_claimed += multi_claimed
        total_regions += p_regions
        total_agreeing += p_agree
        total_ocr_regions += p_ocr
        total_control += p_ctrl
        total_pua += p_pua
        total_map_errors += p_map

        page_reports.append(
            PageQuality(
                page=page_no,
                pdf_non_furniture_chars=eligible,
                covered_pdf_chars=covered,
                non_furniture_coverage=page_cov,
                pdf_region_canonical_chars=page_canon_total,
                untraceable_chars=page_untraceable,
                insertion_rate=page_ins_rate,
                regions_total=p_regions,
                regions_agreeing=p_agree,
                agrees_with_docling_share=p_agree_share,
                n_control=p_ctrl,
                n_private_use=p_pua,
                n_map_errors=p_map,
                textless=p_textless,
                garbled=p_garbled,
                ocr_regions=p_ocr,
                multi_claimed_chars=multi_claimed,
            )
        )

    doc_cov = (total_covered / total_eligible) if total_eligible > 0 else None
    doc_canon_total = sum(doc_canon_counter.values())
    doc_untraceable = sum((doc_canon_counter - doc_pdf_counter).values())
    doc_ins_rate = (doc_untraceable / doc_canon_total) if doc_canon_total > 0 else 0.0
    doc_agree_share = (total_agreeing / total_regions) if total_regions > 0 else None

    # Re-run the repetition detector on the stripped body to measure any furniture leak.
    leaked_ids = detect_repeated_furniture_block_ids(cleaned_doc.blocks, cleaned_doc.page_count)
    body_text_blocks = [b for b in cleaned_doc.blocks if b.label != BlockLabel.TABLE]
    leak_count = len(leaked_ids)
    leak_pct = (leak_count / len(body_text_blocks) * 100.0) if body_text_blocks else 0.0

    return QualityReport(
        non_furniture_coverage=doc_cov,
        pdf_non_furniture_chars=total_eligible,
        covered_pdf_chars=total_covered,
        insertion_rate=doc_ins_rate,
        untraceable_chars=doc_untraceable,
        agrees_with_docling_share=doc_agree_share,
        n_control=total_control,
        n_private_use=total_pua,
        n_map_errors=total_map_errors,
        furniture_removed_total=furniture_report.removed_total,
        furniture_by_reason=dict(furniture_report.by_reason),
        furniture_samples=furniture_report.samples,
        furniture_leak_blocks=leak_count,
        furniture_leak_pct=leak_pct,
        textless_pages=preflight.textless_pages,
        garbled_pages=preflight.garbled_pages,
        ocr_regions=total_ocr_regions,
        blocks_by_label=cleaned_doc.label_counts(),
        tables=len(cleaned_doc.tables),
        table_cells=total_table_cells,
        short_cells_vs_docling=short_cells_vs_docling,
        timings=timings,
        multi_claimed_chars=total_multi_claimed,
        pages=tuple(page_reports),
        model_snapshots=dict(cleaned_doc.model_snapshots),
    )
