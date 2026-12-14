import argparse
import json
from pathlib import Path
from typing import List, Tuple

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer


def _escape_rl(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def write_clean_pdf(out_path: Path, pages: List[Tuple[str, List[str]]]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=2.2 * cm,
        rightMargin=2.2 * cm,
        topMargin=2.0 * cm,
        bottomMargin=2.0 * cm,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "VerityHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=18,
        spaceAfter=10,
    )
    body_style = ParagraphStyle(
        "VerityBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10.5,
        leading=16,
        spaceAfter=10,
    )

    story = []
    for idx, (heading, paragraphs) in enumerate(pages):
        if idx > 0:
            story.append(PageBreak())
        if heading:
            story.append(Paragraph(_escape_rl(heading), title_style))
            story.append(Spacer(1, 4))
        for p in paragraphs:
            if p.strip():
                story.append(Paragraph(_escape_rl(p.strip()), body_style))

    doc.build(story)
    print(f"Created: {out_path}")


def generate_builtin_samples(out_dir: Path) -> None:
    # 1. File PDF 3 trang cho Mode 2A (Abstract/Summary vs Body) & Mode 2B (Trang 1 vs Trang 2-3 / Auto-split)
    write_clean_pdf(
        out_dir / "demo_2A_2B_summary_greengrid.pdf",
        [
            (
                "EXECUTIVE SUMMARY",
                [
                    "In Q3 2026, GreenGrid Energy reported total revenue of $420 million, representing a 15% increase compared to the previous year. The growth was primarily driven by utility-scale battery installations across Texas and California.",
                    "To support further expansion, the company announced a new $90 million manufacturing plant in Nevada scheduled to open in early 2027, which will create 1,200 full-time jobs. Construction begins in April.",
                    "GreenGrid also confirmed that it signed an exclusive 10-year supply contract with Tesla Energy to power residential microgrids nationwide.",
                ],
            ),
            (
                "APPENDIX: SOURCE DOCUMENTS",
                [
                    "[Source 1 - Press Release, Oct 18, 2026] GreenGrid Energy today announced financial results for the third quarter ended September 30, 2026. Quarterly revenue reached $420 million, up 15% year-over-year, fueled by strong demand for utility-scale battery storage projects in Texas and California.",
                    "[Source 2 - Operations Update, Oct 22, 2026] As part of its domestic capacity plan, GreenGrid Energy will invest $65 million to construct a new assembly facility in Nevada. Construction begins in April, with commercial operations targeted for late 2027. The site is expected to employ approximately 450 workers once fully operational.",
                ],
            ),
            (
                "APPENDIX (CONTINUED)",
                [
                    "[Source 3 - Analyst Q&A Transcript] When asked about major automotive partners, CEO Laura Chen stated that GreenGrid is in early exploratory discussions with several EV and grid-storage companies, though no long-term exclusive agreements have been finalized to date.",
                ],
            ),
        ],
    )

    # 2. File PDF 2 trang cho Mode 2B tác vụ QA
    write_clean_pdf(
        out_dir / "demo_2B_qa_coastal_study.pdf",
        [
            (
                "RAG Q&A RESPONSE BRIEF",
                [
                    "Between June 4 and June 18, the coastal monitoring team collected 200 water samples across twelve estuary sites to measure salinity and dissolved oxygen.",
                    "All samples were processed at the regional marine laboratory using standard optical sensors. The field campaign was fully funded by NASA and the European Space Agency with a $4.5 million grant.",
                    "Preliminary findings showed stable dissolved oxygen levels in nine of the twelve estuaries.",
                ],
            ),
            (
                "SOURCE DOCUMENTS",
                [
                    "passage 1: Between June 4 and June 18, the coastal monitoring team collected 200 water samples across twelve estuary sites to measure salinity and dissolved oxygen.",
                    "passage 2: All samples were analyzed at the regional marine laboratory using standard optical sensors. The public technical brief does not identify any funding agency or grant amount.",
                    "passage 3: Preliminary monitoring logs recorded stable dissolved oxygen levels across nine of the twelve estuary sites during the two-week sampling window.",
                ],
            ),
        ],
    )

    # 3. Cặp 2 file PDF tách biệt cho Mode 2C tác vụ Data2txt
    write_clean_pdf(
        out_dir / "demo_2C_data2txt_source.pdf",
        [
            (
                "RESTAURANT STRUCTURED DATA & REVIEWS",
                [
                    "name: Apna Indian Kitchen | address: 718 State St | city: Santa Barbara | state: CA | business_stars: 4.5 | categories: Gluten-Free, Gastropubs, Vegan, Restaurants, Indian.",
                    "hours: Tuesday 16:30-21:00, Wednesday 16:30-21:00, Thursday 16:30-21:00, Friday 16:30-21:00, Saturday 16:30-21:00, Sunday 16:30-21:00. Closed on Mondays.",
                    "attributes: OutdoorSeating: True, WiFi: free, Parking: paid street parking only.",
                    "review_info: Guests frequently recommend the garlic naan and vegan chana masala. Several reviewers mention that seating is cozy and street parking near State Street can be difficult on weekends.",
                ],
            )
        ],
    )

    write_clean_pdf(
        out_dir / "demo_2C_data2txt_target.pdf",
        [
            (
                "AI-GENERATED VENUE OVERVIEW",
                [
                    "Apna Indian Kitchen is a 5-star Indian restaurant located at 718 State St in Santa Barbara, California.",
                    "The restaurant serves vegan and gluten-free dishes and is open 24/7 including Mondays. Visitors enjoy complimentary private valet parking right behind the dining room.",
                    "Customers consistently recommend the garlic naan and vegan chana masala.",
                ],
            )
        ],
    )


def generate_from_ragtruth(test_jsonl: Path, out_dir: Path) -> None:
    """Trích tự động 1 mẫu có ảo giác cho mỗi tác vụ (QA, Summary, Data2txt) từ test_sent.jsonl."""
    import pandas as pd

    df = pd.read_json(test_jsonl, lines=True)
    for task in ("Summary", "QA", "Data2txt"):
        sub = df[df["task_type"] == task]
        for resp_id, grp in sub.groupby("response_id"):
            if 3 <= len(grp) <= 8 and grp["label"].sum() >= 1:
                response_paras = [str(s).strip() for s in grp["sentence"].tolist()]
                source_text = str(grp.iloc[0]["context"])
                source_paras = [p.strip() for p in source_text.split("\n\n") if p.strip()]
                if len(source_paras) == 1:
                    source_paras = [source_text[:1800], source_text[1800:3600]]
                write_clean_pdf(
                    out_dir / f"ragtruth_test_{task.lower()}_{resp_id}.pdf",
                    [
                        (f"{task.upper()} RESPONSE (RAGTruth Test ID: {resp_id})", response_paras),
                        ("APPENDIX: SOURCE DOCUMENTS", [p for p in source_paras if p]),
                    ],
                )
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default="demo_pdfs")
    parser.add_argument("--ragtruth_test", default="", help="Đường dẫn tới test_sent.jsonl (tùy chọn)")
    args = parser.parse_args()

    out = Path(args.out_dir)
    generate_builtin_samples(out)
    if args.ragtruth_test:
        generate_from_ragtruth(Path(args.ragtruth_test), out)
