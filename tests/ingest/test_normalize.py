"""Unit and Hypothesis tests for generic furniture stripping, search_normalize, INR, and excl codes."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from proviso.ingest import (
    BBox,
    Block,
    BlockLabel,
    ParsedDocument,
    Span,
    TableBlock,
    TableCell,
    normalize_excl_code,
    parse_inr,
    search_normalize,
    strip_page_furniture,
)


def _a4_bbox(left: float, top: float, right: float, bottom: float) -> BBox:
    return BBox(left=left, top=top, right=right, bottom=bottom, page_width=595.0, page_height=842.0)


def _make_block(
    block_id: str,
    page: int,
    bbox: BBox,
    text: str,
    *,
    label: BlockLabel = BlockLabel.TEXT,
) -> Block:
    return Block(
        block_id=block_id,
        label=label,
        text=text,
        docling_text=text,
        spans=(Span(page=page, bbox=bbox),),
    )


def _format_inr_indian(amount: int) -> str:
    """Format a non-negative integer using Indian lakh/crore comma grouping."""
    digits = str(amount)
    if len(digits) <= 3:
        return digits
    head, tail = digits[:-3], digits[-3:]
    groups: list[str] = []
    while len(head) > 2:
        groups.append(head[-2:])
        head = head[:-2]
    if head:
        groups.append(head)
    groups.reverse()
    return f"{','.join(groups)},{tail}"


def test_strip_page_furniture_generic_rules_without_insurer_regexes() -> None:
    blocks: list[Block] = []
    tables: list[TableBlock] = []
    bid = 0

    for page in range(1, 6):
        # 1. Docling FURNITURE header.
        blocks.append(
            _make_block(
                f"b{bid:05d}",
                page,
                _a4_bbox(40, 10, 550, 26),
                "Star Health and Allied Insurance Co. Ltd.",
                label=BlockLabel.PAGE_HEADER,
            )
        )
        bid += 1

        # 2. Mid-top repeated banner (HDFC style at y ~ 20%, outside 8% edge band!).
        blocks.append(
            _make_block(
                f"b{bid:05d}",
                page,
                _a4_bbox(50, 160, 540, 180),
                "HDFC ERGO General Insurance Company Limited - Policy Wording - my: Optima Secure",
                label=BlockLabel.HEADING,
            )
        )
        bid += 1

        # 3. Repeated disclaimer on every page at stable height (~82%).
        blocks.append(
            _make_block(
                f"b{bid:05d}",
                page,
                _a4_bbox(50, 685, 540, 705),
                "Note: In case of any conflict, policy wording terms shall prevail.",
            )
        )
        bid += 1

        # 4. Generic page-number line ("Page x of 5").
        blocks.append(
            _make_block(
                f"b{bid:05d}",
                page,
                _a4_bbox(420, 800, 540, 820),
                f"Page {page} of 5",
            )
        )
        bid += 1

        # 5. Unique body clause mentioning UIN, CIN, and IRDAI Reg -> MUST BE KEPT!
        blocks.append(
            _make_block(
                f"b{bid:05d}",
                page,
                _a4_bbox(54, 300, 540, 360),
                (
                    f"4.{page} This policy (UIN: SHAHLIP26045V042526, IRDAI Reg. No. 129, "
                    "CIN: L66010TN2005PLC056649) covers inpatient hospitalisation."
                ),
            )
        )
        bid += 1

        # 6. Table on each page with a repeated header row -> MUST NOT BE TOUCHED!
        tbl_bbox = _a4_bbox(54, 420, 540, 520)
        tables.append(
            TableBlock(
                table_id=f"t{page:04d}",
                spans=(Span(page=page, bbox=tbl_bbox),),
                cells=(
                    TableCell(
                        row=0,
                        col=0,
                        row_span=1,
                        col_span=1,
                        is_col_header=True,
                        is_row_header=False,
                        bbox=_a4_bbox(54, 420, 280, 445),
                        page=page,
                        text="Benefit",
                        docling_text="Benefit",
                    ),
                    TableCell(
                        row=0,
                        col=1,
                        row_span=1,
                        col_span=1,
                        is_col_header=True,
                        is_row_header=False,
                        bbox=_a4_bbox(280, 420, 540, 445),
                        page=page,
                        text="Limit",
                        docling_text="Limit",
                    ),
                    TableCell(
                        row=1,
                        col=0,
                        row_span=1,
                        col_span=1,
                        is_col_header=False,
                        is_row_header=False,
                        bbox=_a4_bbox(54, 445, 280, 470),
                        page=page,
                        text=f"Item {page}",
                        docling_text=f"Item {page}",
                    ),
                    TableCell(
                        row=1,
                        col=1,
                        row_span=1,
                        col_span=1,
                        is_col_header=False,
                        is_row_header=False,
                        bbox=_a4_bbox(280, 445, 540, 470),
                        page=page,
                        text="Rs. 5,000/-",
                        docling_text="Rs. 5,000/-",
                    ),
                ),
            )
        )
        blocks.append(
            _make_block(
                f"b{bid:05d}",
                page,
                tbl_bbox,
                f"[Table t{page:04d}: 2x2]",
                label=BlockLabel.TABLE,
            )
        )
        bid += 1

    # Also test a one-off bare page number in the bottom 8% edge band.
    blocks.append(_make_block("b99999", 1, _a4_bbox(290, 810, 310, 828), "1"))

    doc = ParsedDocument(
        sha256="a" * 64,
        page_count=5,
        blocks=tuple(blocks),
        tables=tuple(tables),
    )

    cleaned, report = strip_page_furniture(doc)

    assert report.by_reason["docling_label"] == 5
    # Banner (5) + disclaimer (5) + "Page # of 5" (5) caught by repetition detector
    assert report.by_reason["repeated_text"] == 15
    # Bare page number "1" in the bottom 8% band caught by page_number detector
    assert report.by_reason["page_number"] == 1
    assert report.removed_total == 21
    assert len(report.samples) <= 10
    assert len(report.removed_spans) == 21

    # All 5 UIN-mentioning body clauses and all 5 tables survive completely intact.
    kept_text = [b for b in cleaned.blocks if b.label != BlockLabel.TABLE]
    assert len(kept_text) == 5
    for idx, block in enumerate(kept_text, start=1):
        assert f"4.{idx} This policy (UIN: SHAHLIP26045V042526" in block.text
    assert len(cleaned.tables) == 5
    for tbl in cleaned.tables:
        assert tbl.cells[0].text == "Benefit"
        assert tbl.cells[1].text == "Limit"


def test_strip_page_furniture_removes_standalone_page_x_of_y_on_short_doc() -> None:
    doc = ParsedDocument(
        sha256="b" * 64,
        page_count=1,
        blocks=(
            _make_block("b00000", 1, _a4_bbox(40, 810, 550, 830), "Page 3 of 42"),
            _make_block("b00001", 1, _a4_bbox(54, 150, 540, 200), "1.1 Operative clause."),
        ),
        tables=(),
    )
    cleaned, report = strip_page_furniture(doc)
    assert report.by_reason == {"page_number": 1}
    assert [b.text for b in cleaned.blocks] == ["1.1 Operative clause."]


def test_strip_page_furniture_keeps_numbered_clauses_at_same_height() -> None:
    blocks: list[Block] = []
    for page in range(1, 6):
        # 5 pages with identical clause wording at the exact same vertical height,
        # differing only in clause number (plus a marker-bearing list_item).
        blocks.append(
            _make_block(
                f"b{page:05d}",
                page,
                _a4_bbox(54, 300, 540, 360),
                f"4.{page} The Company shall indemnify admissible hospitalisation expenses.",
            )
        )
        letter = chr(ord("a") + page - 1)
        item_text = f"({letter}) Subject to policy terms and conditions."
        blocks.append(
            Block(
                block_id=f"l{page:05d}",
                label=BlockLabel.LIST_ITEM,
                text=item_text,
                docling_text=item_text,
                marker=f"({letter})",
                spans=(Span(page=page, bbox=_a4_bbox(72, 380, 540, 410)),),
            )
        )

    doc = ParsedDocument(
        sha256="c" * 64,
        page_count=5,
        blocks=tuple(blocks),
        tables=(),
    )
    cleaned, report = strip_page_furniture(doc)

    assert report.removed_total == 0
    assert report.by_reason == {}
    assert len(cleaned.blocks) == 10
    for page in range(1, 6):
        assert any(b.text.startswith(f"4.{page} The Company") for b in cleaned.blocks)


def test_search_normalize_folds_ligatures_quotes_dashes_hyphens_and_case() -> None:
    raw = (
        "4.1  Bene\ufb01ts\u00a0for \u201cpre- existing\u201d and Pre-\nExisting "
        "or Co-\npayment under Code- Excl04 with short\u2013term\u2019s check (1 - PREAMBLE)."
    )
    cleaned = search_normalize(raw)
    assert cleaned == (
        '4.1 benefits for "pre-existing" and pre-existing or co-payment under '
        "code-excl04 with short-term's check (1 - preamble)."
    )
    assert search_normalize(cleaned) == cleaned


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Code- Excl01", "code-excl01"),
        ("Code- Excl02", "code-excl02"),
        ("pre- existing", "pre-existing"),
        ("non- disclosure", "non-disclosure"),
        ("pre- authorization", "pre-authorization"),
        ("parents- in", "parents-in"),
        ("1 - PREAMBLE", "1 - preamble"),
        ("Section 4 \u2014 Exclusions", "section 4 - exclusions"),
    ],
)
def test_search_normalize_hyphen_and_dash_cases(raw: str, expected: str) -> None:
    assert search_normalize(raw) == expected
    assert search_normalize(expected) == expected


@given(st.text(max_size=120))
def test_search_normalize_is_idempotent(sample: str) -> None:
    once = search_normalize(sample)
    twice = search_normalize(once)
    assert twice == once


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Rs. 10,00,000/-", 1_000_000),
        ("\u20b95,00,000", 500_000),
        ("\u20b9 5,00,000/-", 500_000),
        ("INR 40,000", 40_000),
        ("Rs.5,000/-", 5_000),
        ("Rs 2,000/-", 2_000),
        ("Rupees 50,000", 50_000),
        ("INR 1,50,000.00", 150_000),
        ("5 Lacs", 500_000),
        ("5 Lakh(s)", 500_000),
        ("1.5 lakh", 150_000),
        ("Rs. 2.5 Lakhs", 250_000),
        ("\u20b9 10 Lakh(s)/-", 1_000_000),
        ("2 Crore(s)", 20_000_000),
        ("Rs 1 Cr", 10_000_000),
        ("\u20b9 1.25 Cr.", 12_500_000),
        ("INR 5 Crores", 50_000_000),
        ("10,00,00,000", 100_000_000),
        ("1,000,000", 1_000_000),
        ("Rs. 0", 0),
        # Rejected inputs -> None
        ("25%", None),
        ("5% of Sum Insured", None),
        ("2 per cent", None),
        ("Rs. 100.50", None),
        ("0.000001 lakh", None),
        ("-5,000", None),
        ("Rs. 50,000 to Rs. 10,00,000", None),
        ("25% or Rs. 40,000", None),
        ("Rs. 1,2,3", None),
        ("Rs. 10,00", None),
        ("At Actuals", None),
        ("", None),
    ],
)
def test_parse_inr_real_world_strings(raw: str, expected: int | None) -> None:
    assert parse_inr(raw) == expected


@given(
    amount=st.integers(min_value=0, max_value=10_000_000_000),
    prefix=st.sampled_from(["", "Rs. ", "Rs.", "\u20b9", "\u20b9 ", "INR "]),
    suffix=st.sampled_from(["", "/-", " /-"]),
)
def test_parse_inr_indian_grouping_roundtrip(
    amount: int,
    prefix: str,
    suffix: str,
) -> None:
    formatted = f"{prefix}{_format_inr_indian(amount)}{suffix}"
    assert parse_inr(formatted) == amount


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Code-Excl04", "Excl04"),
        ("Code \u2013 Excl 04", "Excl04"),
        ("Code: Excl04", "Excl04"),
        ("(Code-Excl04)", "Excl04"),
        ("Excl. 4", "Excl04"),
        ("EXCL 01", "Excl01"),
        ("Code - Excl 18", "Excl18"),
        ("Section 6.1 (Code-Excl01) Pre-Existing Disease", "Excl01"),
        ("Code-Excl04 (Excl 4)", "Excl04"),
        # Out of IRDAI 01-18 range or ambiguous -> None
        ("Code-Excl00", None),
        ("Code-Excl19", None),
        ("Code-Excl99", None),
        ("Code-Excl104", None),
        ("Code-Excl01 and Code-Excl02", None),
        ("Excluded expenses", None),
        ("", None),
    ],
)
def test_normalize_excl_code(raw: str, expected: str | None) -> None:
    assert normalize_excl_code(raw) == expected
