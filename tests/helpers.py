# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# types-reportlab leaves Canvas/TextObject/Table methods (setFont, drawString,
# drawRightString, beginText, drawText, transform, setStyle, wrapOn, drawOn)
# partially untyped. Confine this suppression to test-only PDF generation here;
# never disable rules in src/.
"""Shared test utilities: ANSI stripping and ReportLab synthetic PDF builders."""

import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Table, TableStyle

# Typer forces Rich colour output when GITHUB_ACTIONS is set, styling tokens
# such as "-" and "-revision" separately; strip ANSI escapes before matching.
_ANSI_ESCAPE: re.Pattern[str] = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def strip_ansi(text: str) -> str:
    """Remove ANSI terminal escape sequences from CLI output."""
    return _ANSI_ESCAPE.sub("", text)


def make_simple_pdf(
    path: Path,
    *,
    pages: int = 1,
    label: str = "Sample Policy",
    blank_pages: tuple[int, ...] = (),
    extra_lines: tuple[str, ...] = (),
) -> Path:
    """Write a lightweight multi-page digital PDF using ReportLab.

    Non-blank pages carry enough text (>= 20 non-whitespace characters) to count
    as having a native text layer; any 1-based page number listed in
    *blank_pages* is emitted with no text so ``preflight_pdf`` flags it as
    textless. *extra_lines* are drawn on page 1 (for cover-page UIN checks).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf = Canvas(str(path), pagesize=A4)
    _, height = A4
    blank_set = set(blank_pages)
    for page_no in range(1, pages + 1):
        if page_no not in blank_set:
            pdf.setFont("Helvetica", 11)
            y = height - 72
            pdf.drawString(72, y, f"{label} - Policy Wording - Page {page_no} of {pages}")
            if page_no == 1:
                for extra in extra_lines:
                    y -= 18
                    pdf.drawString(72, y, extra)
        pdf.showPage()
    pdf.save()
    return path


def make_synthetic_policy_pdf(path: Path) -> Path:
    """Generate a 3-page synthetic Indian health policy PDF for Docling smoke tests.

    Includes:
    - Repeated header and footer page number (``Page x of 3``) on every page
    - Numbered list items (``1.``, ``2.``, ``3.``) so Docling captures ``ListItem.marker``
    - A small structured sub-limit table
    - A visible hyphen at a line break (``pre-`` + ``authorization``; soft-hyphen
      codepoints ``U+00AD``/``U+FFFE``/``U+0002`` are covered in pure ``Glyph`` tests)
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf = Canvas(str(path), pagesize=A4)
    width, height = A4
    total_pages = 3

    def _draw_furniture(page_no: int) -> None:
        pdf.setFont("Helvetica", 8)
        pdf.drawString(54, height - 28, "Test Insurer Ltd. | Standard Health Policy")
        pdf.drawRightString(width - 54, height - 28, "UIN: TESTHLIP00000V000000")
        pdf.drawRightString(width - 54, 24, f"Page {page_no} of {total_pages}")

    # Page 1: Heading, line-end hyphen wrap, and a numbered list.
    _draw_furniture(1)
    pdf.setFont("Helvetica-Bold", 14)
    pdf.drawString(54, height - 90, "1. Operative Clause and Coverage")
    lines_p1 = [
        "The Company agrees to indemnify Medical Expenses incurred during Hospitalisation",
        "for a minimum period of 24 consecutive hours after pre-",
        "authorization in a Network Hospital.",
        "Note: Expenses incurred for Day Care Treatment do not require 24 hours stay.",
    ]
    para = pdf.beginText(54, height - 125)
    para.setFont("Helvetica", 11)
    para.setLeading(13)
    para.textLines(lines_p1)
    pdf.drawText(para)

    pdf.setFont("Helvetica", 11)
    y = height - 125 - len(lines_p1) * 13 - 16
    list_lines = [
        "1. Room, Boarding, Nursing Expenses as provided by the Hospital.",
        "2. Intensive Care Unit (ICU) charges up to policy sub-limits.",
        "3. Surgeon, Anaesthetist, Medical Practitioner, Consultants fees.",
    ]
    for item in list_lines:
        pdf.drawString(72, y, item)
        y -= 18
    pdf.showPage()

    # Page 2: Sub-limit schedule table.
    _draw_furniture(2)
    pdf.setFont("Helvetica-Bold", 14)
    pdf.drawString(54, height - 90, "2. Schedule of Sub-Limits")
    pdf.setFont("Helvetica", 11)
    pdf.drawString(
        54,
        height - 120,
        "The following monetary caps apply per Policy Year under this wording:",
    )
    table_data = [
        ["Benefit", "Sub-Limit", "Basis"],
        ["Room Rent", "Rs. 5,000/-", "Per day"],
        ["ICU Charges", "Rs. 10,000/-", "Per day"],
        ["Cataract", "Rs. 40,000/-", "Per eye"],
        ["Road Ambulance", "Rs. 2,000/-", "Per hospitalisation"],
    ]
    tbl = Table(table_data, colWidths=[140, 120, 150])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("GRID", (0, 0), (-1, -1), 0.75, colors.black),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    _, tbl_h = tbl.wrapOn(pdf, width - 108, height)
    tbl.drawOn(pdf, 54, height - 150 - tbl_h)
    pdf.showPage()

    # Page 3: Exclusions.
    _draw_furniture(3)
    pdf.setFont("Helvetica-Bold", 14)
    pdf.drawString(54, height - 90, "3. Exclusions and Co-payment")
    pdf.setFont("Helvetica", 11)
    y = height - 125
    lines_p3 = [
        "1. Code-Excl01: Pre-Existing Diseases are excluded for 36 months from inception.",
        "2. Code-Excl04: Investigation and Evaluation expenses without active treatment.",
        "3. Co-payment: Every admissible claim is subject to a 5% mandatory co-payment.",
    ]
    for line in lines_p3:
        pdf.drawString(72, y, line)
        y -= 18
    pdf.showPage()

    pdf.save()
    return path


def make_matrix_scaled_pdf(path: Path) -> Path:
    """Create a 1-page PDF using font size 1.0 with a 12x affine transform matrix."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf = Canvas(str(path), pagesize=A4)
    pdf.saveState()
    pdf.transform(12, 0, 0, 12, 72, 700)
    pdf.setFont("Helvetica", 1)
    pdf.drawString(0, 0, "fixed floor specified")
    pdf.restoreState()
    pdf.showPage()
    pdf.save()
    return path


def make_tracked_heading_pdf(path: Path) -> Path:
    """Create a 1-page PDF with wide character tracking (``charSpace``) on a heading."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf = Canvas(str(path), pagesize=A4)
    text_obj = pdf.beginText(72, 700)
    text_obj.setFont("Helvetica-Bold", 12)
    text_obj.setCharSpace(3.0)
    text_obj.textLine("POLICY WORDINGS")
    pdf.drawText(text_obj)
    pdf.showPage()
    pdf.save()
    return path


def make_two_column_justified_pdf(path: Path) -> Path:
    """Create a 1-page two-column PDF with wide inter-word spacing (justified look)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf = Canvas(str(path), pagesize=A4)

    left_col = pdf.beginText(54, 720)
    left_col.setFont("Helvetica", 11)
    left_col.setWordSpace(6.0)
    left_col.textLine("This is Your policy wording")
    left_col.textLine("covering inpatient care.")
    pdf.drawText(left_col)

    right_col = pdf.beginText(320, 720)
    right_col.setFont("Helvetica", 11)
    right_col.setWordSpace(6.0)
    right_col.textLine("AYUSH Medical cover applies")
    right_col.textLine("at registered hospitals.")
    pdf.drawText(right_col)

    pdf.showPage()
    pdf.save()
    return path
