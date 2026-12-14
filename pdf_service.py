from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import fitz

import config
from pipeline import SentenceItem, SentenceSplitter

_PAGE_NUM_RE = re.compile(r"^(?:page\s+)?\d+(?:\s*(?:/|of)\s*\d+)?$", re.IGNORECASE)
_APPENDIX_HEADING_RE = re.compile(
    r"^(?:\d+\.?\s+)?(?:appendix(?:\s*[:\-].*)?|source\s+documents?|sources|reference(?:s)?(?:\s+documents?)?)\s*$",
    re.IGNORECASE,
)
_SUMMARY_HEADING_RE = re.compile(
    r"^(?:\d+\.?\s+)?(?:abstract|executive\s+summary|summary)\b",
    re.IGNORECASE,
)
_BODY_START_RE = re.compile(
    r"^(?:\d+\.?\s+)?(?:introduction|background|overview|1\.?\s+[A-Z]|main\s+report|details|appendix|source\s+documents?)",
    re.IGNORECASE,
)


def parse_page_spec(spec: str, total_pages: int) -> Set[int]:
    s = (spec or "").strip()
    if not s or not re.match(r"^\d+(?:\s*-\s*\d+)?(?:\s*,\s*\d+(?:\s*-\s*\d+)?)*$", s):
        raise ValueError(f"Định dạng khoảng trang không hợp lệ: '{spec}'.")
    pages: Set[int] = set()
    for part in s.split(","):
        bounds = [int(x.strip()) for x in part.split("-")]
        start = bounds[0]
        end = bounds[1] if len(bounds) == 2 else start
        if start < 1 or end < start or end > total_pages:
            raise ValueError(
                f"Khoảng trang '{part.strip()}' vượt phạm vi tài liệu (tổng số trang: {total_pages})."
            )
        pages.update(range(start, end + 1))
    return pages


def clean_pdf_page_text(raw_text: str) -> str:
    if not raw_text:
        return ""
    text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", raw_text)
    cleaned_lines: List[str] = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            cleaned_lines.append("")
            continue
        if _PAGE_NUM_RE.match(s):
            continue
        cleaned_lines.append(s)

    paragraphs: List[str] = []
    buf: List[str] = []
    for line in cleaned_lines:
        if not line:
            if buf:
                paragraphs.append(" ".join(buf))
                buf = []
        else:
            if _APPENDIX_HEADING_RE.match(line) or _SUMMARY_HEADING_RE.match(line) or _BODY_START_RE.match(line):
                if buf:
                    paragraphs.append(" ".join(buf))
                    buf = []
                paragraphs.append(line)
            else:
                buf.append(line)
    if buf:
        paragraphs.append(" ".join(buf))
    return "\n\n".join(paragraphs)


def extract_pages_text(pdf_bytes: bytes) -> List[str]:
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"Không mở được file PDF: {exc}") from exc

    try:
        if doc.page_count == 0:
            raise ValueError("File PDF không có trang nào.")
        if doc.page_count > config.MAX_PDF_PAGES:
            raise ValueError(
                f"File PDF có {doc.page_count} trang, vượt giới hạn {config.MAX_PDF_PAGES} trang."
            )
        pages = [clean_pdf_page_text(page.get_text("text")) for page in doc]
    finally:
        doc.close()

    total_chars = sum(len(re.sub(r"\s+", "", p)) for p in pages)
    if total_chars < 30:
        raise ValueError(
            "File PDF không có lớp văn bản. Hệ thống hiện chỉ hỗ trợ PDF dạng text-selectable."
        )
    return pages


def _split_heading_filter(text: str) -> bool:
    s = text.strip()
    if len(s.split()) < 4 and not s.endswith((".", "!", "?")):
        return False
    if _APPENDIX_HEADING_RE.match(s) or _SUMMARY_HEADING_RE.match(s):
        return False
    return True


def prepare_pdf_inputs(
    pdf_mode: str,
    target_bytes: bytes,
    splitter: SentenceSplitter,
    source_bytes: Optional[bytes] = None,
    text_pages: str = "",
    source_pages: str = "",
    auto_split_heading: bool = False,
) -> Tuple[str, List[SentenceItem], int]:
    target_pages_text = extract_pages_text(target_bytes)
    total_pages = len(target_pages_text)

    if pdf_mode == "2C":
        if not source_bytes:
            raise ValueError("Chế độ 2C yêu cầu tải lên cả Source PDF và Target PDF.")
        source_pages_text = extract_pages_text(source_bytes)
        source_context = "\n\n".join(p for p in source_pages_text if p.strip())
        sentences: List[SentenceItem] = []
        next_id = 0
        for p_idx, p_text in enumerate(target_pages_text, start=1):
            for s in splitter.split(p_text, page=p_idx, start_id=next_id):
                if _split_heading_filter(s.text):
                    s.sent_id = next_id
                    sentences.append(s)
                    next_id += 1
        return source_context, sentences[: config.MAX_PDF_SENTENCES], total_pages

    if pdf_mode == "2B":
        if auto_split_heading:
            split_page_idx: Optional[int] = None
            split_para_idx: Optional[int] = None
            for p_idx, p_text in enumerate(target_pages_text):
                paras = p_text.split("\n\n")
                for j, para in enumerate(paras):
                    first_line = para.splitlines()[0].strip() if para.strip() else ""
                    if _APPENDIX_HEADING_RE.match(first_line):
                        split_page_idx = p_idx
                        split_para_idx = j
                        break
                if split_page_idx is not None:
                    break

            if split_page_idx is None:
                raise ValueError(
                    "Không tìm thấy tiêu đề tách mục (APPENDIX / SOURCE DOCUMENTS / REFERENCE) trong PDF. "
                    "Vui lòng bỏ chọn tự động tách và nhập số trang thủ công."
                )

            target_chunks_by_page: List[Tuple[int, str]] = []
            source_chunks: List[str] = []
            for p_idx, p_text in enumerate(target_pages_text):
                if p_idx < split_page_idx:
                    target_chunks_by_page.append((p_idx + 1, p_text))
                elif p_idx == split_page_idx:
                    paras = p_text.split("\n\n")
                    before = "\n\n".join(paras[:split_para_idx]).strip()
                    after = "\n\n".join(paras[split_para_idx + 1 :]).strip()
                    if before:
                        target_chunks_by_page.append((p_idx + 1, before))
                    if after:
                        source_chunks.append(after)
                else:
                    if p_text.strip():
                        source_chunks.append(p_text)

            source_context = "\n\n".join(source_chunks).strip()
            if not source_context:
                raise ValueError("Phần sau tiêu đề APPENDIX/SOURCE không có nội dung văn bản để đối chiếu.")
            sentences = []
            next_id = 0
            for page_no, p_text in target_chunks_by_page:
                for s in splitter.split(p_text, page=page_no, start_id=next_id):
                    if _split_heading_filter(s.text):
                        s.sent_id = next_id
                        sentences.append(s)
                        next_id += 1
            return source_context, sentences[: config.MAX_PDF_SENTENCES], total_pages

        t_pages = parse_page_spec(text_pages, total_pages)
        s_pages = parse_page_spec(source_pages, total_pages)
        if t_pages & s_pages:
            raise ValueError("Trang cần kiểm tra và trang chứa nguồn không được trùng nhau.")

        source_context = "\n\n".join(
            target_pages_text[p - 1] for p in sorted(s_pages) if target_pages_text[p - 1].strip()
        )
        sentences = []
        next_id = 0
        for p in sorted(t_pages):
            for s in splitter.split(target_pages_text[p - 1], page=p, start_id=next_id):
                if _split_heading_filter(s.text):
                    s.sent_id = next_id
                    sentences.append(s)
                    next_id += 1
        return source_context, sentences[: config.MAX_PDF_SENTENCES], total_pages

    # Mode 2A: 1 PDF tự kiểm tra chéo (Abstract / Executive Summary vs. Body)
    if total_pages >= 2:
        p1_paras = [p.strip() for p in target_pages_text[0].split("\n\n") if p.strip()]
        body_break = None
        for idx, para in enumerate(p1_paras):
            if idx >= 1 and _BODY_START_RE.match(para.splitlines()[0].strip()):
                body_break = idx
                break

        if body_break is not None and body_break >= 1:
            summary_text = "\n\n".join(p1_paras[:body_break])
            p1_body = "\n\n".join(p1_paras[body_break:])
            body_text = "\n\n".join([p1_body] + target_pages_text[1:])
        else:
            summary_text = target_pages_text[0]
            body_text = "\n\n".join(target_pages_text[1:])
    else:
        paras = [p.strip() for p in target_pages_text[0].split("\n\n") if p.strip()]
        if len(paras) < 2:
            raise ValueError(
                "Chế độ 2A cần tài liệu có ít nhất 2 đoạn hoặc 2 trang để tách phần Tóm tắt và Thân bài."
            )
        body_break = None
        for idx, para in enumerate(paras):
            if idx >= 1 and _BODY_START_RE.match(para.splitlines()[0].strip()):
                body_break = idx
                break
        if body_break is None:
            body_break = max(1, len(paras) // 3)
        summary_text = "\n\n".join(paras[:body_break])
        body_text = "\n\n".join(paras[body_break:])

    sentences = []
    next_id = 0
    for s in splitter.split(summary_text, page=1, start_id=0):
        if _split_heading_filter(s.text):
            s.sent_id = next_id
            sentences.append(s)
            next_id += 1

    return body_text, sentences[: config.MAX_PDF_SENTENCES], total_pages


def _find_sentence_clip_rect(page: fitz.Page, sentence_text: str) -> Optional[fitz.Rect]:
    """Bước 1 của Sentence Clipping: tìm khung bao của cả câu bị lỗi trên trang PDF."""
    rects = page.search_for(sentence_text)
    if not rects:
        words = sentence_text.split()
        if len(words) >= 6:
            head_rects = page.search_for(" ".join(words[:6]))
            tail_rects = page.search_for(" ".join(words[-6:]))
            if head_rects and tail_rects:
                rects = [head_rects[0], tail_rects[0]]
            elif head_rects:
                rects = [head_rects[0]]
            elif tail_rects:
                rects = [tail_rects[0]]

    if not rects:
        return None

    clip = fitz.Rect(rects[0])
    for r in rects[1:]:
        clip.include_rect(r)
    return fitz.Rect(
        max(0.0, clip.x0 - 8.0),
        max(0.0, clip.y0 - 4.0),
        min(page.rect.width, clip.x1 + 8.0),
        min(page.rect.height, clip.y1 + 4.0),
    )


def annotate_pdf_highlights(
    target_bytes: bytes,
    sentence_results: List[Dict[str, Any]],
    output_path: Path,
    mode: str = "deberta",
) -> int:
    """Tô đỏ trực tiếp lên PDF gốc bằng kỹ thuật 2 bước Sentence Clipping + gắn Popup Note."""
    doc = fitz.open(stream=target_bytes, filetype="pdf")
    highlight_count = 0

    try:
        for row in sentence_results:
            if not row.get("is_hallucinated"):
                continue
            page_no = row.get("page")
            if not page_no or page_no < 1 or page_no > doc.page_count:
                continue

            page = doc[page_no - 1]
            sent_text = row.get("text", "")
            probs = row.get("probs") or {}
            score = probs.get(mode)
            if score is None:
                score = probs.get("deberta") if probs.get("deberta") is not None else probs.get("bert", 0.0)

            top_ev = ""
            evs = row.get("bm25_evidences") or []
            if evs:
                top_ev = evs[0].get("text", "")[:260]

            clip_rect = _find_sentence_clip_rect(page, sent_text)
            spans = row.get("spans") or []

            targets = [sp["text"] for sp in spans if sp.get("text", "").strip()]
            is_span_level = bool(targets)
            if not targets and sent_text.strip():
                targets = [sent_text.strip()]

            gate_note = " [Soft-Gated by Stage 2]" if row.get("soft_gated") else ""
            cal_note = " [Platt Calibrated]" if row.get("calibrated") else ""

            for target_str in targets:
                quads = page.search_for(target_str, clip=clip_rect, quads=True) if clip_rect else []
                if not quads and clip_rect is None:
                    quads = page.search_for(target_str, quads=True)
                if not quads and len(target_str.split()) > 4:
                    words = target_str.split()
                    mid = len(words) // 2
                    quads = (
                        page.search_for(" ".join(words[:mid]), clip=clip_rect, quads=True)
                        + page.search_for(" ".join(words[mid:]), clip=clip_rect, quads=True)
                    )
                if not quads:
                    continue

                annot = page.add_highlight_annot(quads)
                if row.get("soft_gated"):
                    annot.set_colors(stroke=(0.95, 0.56, 0.14))
                else:
                    annot.set_colors(stroke=(0.95, 0.28, 0.36) if is_span_level else (1.0, 0.62, 0.66))
                annot.set_info(
                    title="Verity Hallucination Audit",
                    content=(
                        f"Hallucination Probability ({mode}{cal_note}): {float(score) * 100:.1f}%{gate_note}\n"
                        f"Flagged: {target_str[:160]}\n"
                        f"BM25 Evidence #1: {top_ev}"
                    ),
                )
                annot.update()
                highlight_count += 1

        output_path.parent.mkdir(parents=True, exist_ok=True)
        doc.save(str(output_path), garbage=3, deflate=True)
    finally:
        doc.close()

    return highlight_count
