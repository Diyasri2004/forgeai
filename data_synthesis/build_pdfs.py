"""Render the synthesized plain-text sources in data_synthesis/sources/ into the PDFs used by the demos.

    python data_synthesis/build_pdfs.py
"""
import re
import shutil
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "sources"
JOBS = {
    "leave_policy.txt": "../demos/hr_policy/docs/leave_policy.pdf",
    "travel_expense_policy.txt": "../demos/hr_policy/docs/travel_expense_policy.pdf",
    "shore_staff_handbook.txt": "../demos/hr_policy/docs/shore_staff_handbook.pdf",
    "supplier_terms_nordmarine.txt": "../demos/ship_spares/docs/supplier_terms_nordmarine.pdf",
    "supplier_terms_pacificmarine.txt": "../demos/ship_spares/docs/supplier_terms_pacificmarine.pdf",
}
# "Documents changed" scenario for regression mode: same sources with edited / removed rules.
V2_EDITS = {
    "leave_policy.txt": [("24 days of paid annual leave per leave year, accruing at 2 days for every completed month of service",
                          "26 days of paid annual leave per leave year, accruing in equal monthly instalments"),
                         ("Up to 5 unused annual leave days", "Up to 7 unused annual leave days"),
                         ("12 days of paid sick leave", "10 days of paid sick leave"),
                         ("Sick leave beyond the 12 paid days", "Sick leave beyond the 10 paid days")],
    "travel_expense_policy.txt": [("capped at INR 7,500 per night", "capped at INR 8,500 per night"),
                                  ("INR 1,200 per full day away", "INR 1,400 per full day away")],
}
V2_DROP_SECTION = {"travel_expense_policy.txt": "8. Phone and internet"}
COPY = {"procurement_guidelines.md": "../demos/ship_spares/docs/procurement_guidelines.md"}


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build(src: Path, dst: Path) -> None:
    ss = getSampleStyleSheet()
    title = ParagraphStyle("t", parent=ss["Title"], fontSize=15, spaceAfter=6)
    h = ParagraphStyle("h", parent=ss["Heading2"], fontSize=12, spaceBefore=10, spaceAfter=4)
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=10, leading=14, spaceAfter=3)
    story, first = [], True
    for line in src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        if first:
            story.append(Paragraph(esc(line), title)); first = False
        elif re.match(r"^\d+\.\s+[A-Z]", line):
            story.append(Paragraph(esc(line), h))
        else:
            story.append(Paragraph(esc(line), body))
    dst.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(dst), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
                      title=src.stem).build(story)


def build_v2() -> None:
    import tempfile
    out = (ROOT / "../demos/hr_policy/docs_v2").resolve()
    out.mkdir(parents=True, exist_ok=True)
    for name in ("leave_policy.txt", "travel_expense_policy.txt", "shore_staff_handbook.txt"):
        text = (SRC / name).read_text(encoding="utf-8")
        for old, new in V2_EDITS.get(name, []):
            assert old in text, f"edit target missing in {name}: {old!r}"
            text = text.replace(old, new)
        if name in V2_DROP_SECTION:
            text = text[: text.index(V2_DROP_SECTION[name])].rstrip() + "\n"
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / name
            tmp.write_text(text, encoding="utf-8")
            build(tmp, out / name.replace(".txt", ".pdf"))
        print("built v2", name)


if __name__ == "__main__":
    for s, d in JOBS.items():
        build(SRC / s, (ROOT / d).resolve())
        print("built", d)
    build_v2()
    for s, d in COPY.items():
        shutil.copy(SRC / s, (ROOT / d).resolve())
        print("copied", d)
