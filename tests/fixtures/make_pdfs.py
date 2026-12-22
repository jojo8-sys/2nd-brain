"""Regenerate the PDFs in the fixture vault. The output is committed, so only run this to change them.

python -m pip install reportlab && python tests/fixtures/make_pdfs.py

The PDFs in `fixtures/pdf/` come from other programs, because each one writes PDF differently:
office-export.md went through pandoc and LibreOffice, and browser-print.html was printed by Chromium.
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.pdfencrypt import StandardEncryption
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.pdfgen import canvas
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

VAULT = Path(__file__).parent / "vault"
STYLES = getSampleStyleSheet()
RULED = TableStyle(
    [
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ]
)


def build(path: Path, title: str, story: list, **options) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(path), pagesize=A4, title=title, author="Fixture", invariant=1, **options).build(
        story
    )


def heading(text: str, level: int = 1) -> Paragraph:
    return Paragraph(text, STYLES[f"Heading{level}"])


def body(text: str) -> Paragraph:
    return Paragraph(text, STYLES["BodyText"])


def lease() -> None:
    build(
        VAULT / "studio" / "lease-summary.pdf",
        "Lease Summary: 14 Harbour Street",
        [
            Paragraph("Lease Summary: 14 Harbour Street", STYLES["Title"]),
            body(
                "Prepared for the tenant on 2 November 2026. The signed lease takes precedence over this summary."
            ),
            heading("Rent and deposit"),
            body(
                "The rent is £2,100 per month, payable in advance on the first working day. "
                "The deposit is two months' rent (£4,200) and is held in a protected scheme."
            ),
            Spacer(1, 6),
            Table(
                [
                    ["Payment", "Amount", "Due"],
                    ["Deposit", "£4,200", "On signing"],
                    ["First month", "£2,100", "15 March 2027"],
                    ["Service charge", "£130", "Quarterly"],
                ],
                style=RULED,
            ),
            heading("Term"),
            body(
                "The lease starts on 15 March 2027 and runs for three years. The tenant has no access before that date."
            ),
            heading("Use of the premises"),
            body(
                "Machinery, extractor fans and other sources of noise must be switched off by 21:00 every day. "
                "No more than 12 people, including staff, may be on the premises at any time."
            ),
            body("Gas cylinders may not be stored on the premises or in the yard."),
            heading("Electricity supply"),
            body(
                "The unit has a single-phase supply rated at 12 kW. The landlord will not pay for an upgrade to "
                "three-phase power."
            ),
        ],
    )


def firing_notes() -> None:
    build(
        VAULT / "learning" / "ceramics-firing.pdf",
        "Firing Ceramics: Study Notes",
        [
            Paragraph("Firing Ceramics: Study Notes", STYLES["Title"]),
            heading("Bisque and glaze firing"),
            body(
                "A bisque firing hardens clay while leaving it porous, so that it can absorb glaze. A glaze firing is "
                "hotter and melts the glaze into a glass that bonds to the clay."
            ),
            body("Clay that is not fully dry can burst below 100 °C because trapped water turns to steam."),
            heading("Quartz inversion"),
            body(
                "At 573 °C quartz changes structure and expands by about one percent. The change reverses on cooling. "
                "Heating or cooling too fast through this point cracks pots, which is called dunting."
            ),
            PageBreak(),
            heading("Cones and temperature"),
            body("Pyrometric cones measure heat work, the combined effect of temperature and time."),
            Spacer(1, 6),
            Table(
                [
                    ["Cone", "Temperature", "Typical use"],
                    ["06", "999 °C", "Bisque"],
                    ["6", "1222 °C", "Mid-range glaze"],
                    ["8", "1263 °C", "Stoneware glaze"],
                    ["10", "1305 °C", "High-fire porcelain"],
                ],
                colWidths=[80, 120, 160],
            ),
            heading("Crazing and shivering"),
            body(
                "Crazing is a network of fine cracks. It appears when the glaze shrinks more than the clay on cooling. "
                "Shivering is the opposite: the glaze shrinks less and flakes off at the edges. Adding silica lowers "
                "the expansion of a glaze and reduces crazing."
            ),
        ],
    )


def scanned_receipt() -> None:
    """A page with only drawn shapes, like a scan: valid, but it contains no text."""
    path = VAULT / "inbox" / "scanned-receipt.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    page = canvas.Canvas(str(path), pagesize=A4, invariant=1)
    page.setTitle("Scanned receipt")
    for row in range(12):
        page.rect(100, 700 - row * 24, 120 + (row * 37) % 180, 8, fill=1)
    page.save()


def locked_statement() -> None:
    build(
        VAULT / "inbox" / "locked-statement.pdf",
        "Locked statement",
        [body("This sentence is behind a password and must never appear in the index.")],
        encrypt=StandardEncryption("fixture-password", canPrint=0),
    )


if __name__ == "__main__":
    lease()
    firing_notes()
    scanned_receipt()
    locked_statement()
