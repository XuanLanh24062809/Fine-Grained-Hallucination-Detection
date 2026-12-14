from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import transformers
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
)

import config

logger = logging.getLogger("verity.pipeline")

_TF_MAJOR = int(transformers.__version__.split(".")[0])
_DTYPE_FP32_KW = {"dtype": torch.float32} if _TF_MAJOR >= 5 else {"torch_dtype": torch.float32}

_WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_SENT_SPLIT_RE = re.compile(
    r"(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bDr)(?<!\bProf)(?<!\bInc)(?<!\bLtd)(?<!\bSt)"
    r"(?<!\bU\.S)(?<!\bU\.K)(?<!\bJan)(?<!\bFeb)(?<!\bAug)(?<!\bOct)(?<!\bNov)(?<!\bDec)"
    r'(?<=[.!?])\s+(?=[A-Z0-9"\'(\[])'
)

# Regex chuẩn hóa Markdown / gạch đầu dòng trước khi tách câu
_MD_HEADING_RE = re.compile(r"^\s*#{1,6}\s+")
_MD_BULLET_RE = re.compile(r"^\s*(?:[*+\-•▪◦–—]|(?:\(?\d{1,3}[.)]))\s+")
_MD_TRAILING_BULLET_RE = re.compile(r"(?:\s+[*•▪◦]+)+\s*$")
_MD_BOLD_RE = re.compile(r"\*\*(.+?)\*\*|__(.+?)__")
_MD_INLINE_CODE_RE = re.compile(r"`([^`]+)`")

# Từ khóa nhận diện câu cần mở rộng truy vấn cục bộ cho BM25
_COREF_TRIGGER_RE = re.compile(
    r"\b(?:it|its|itself|they|them|their|theirs|he|him|his|she|her|hers|"
    r"this|that|these|those|such|former|latter)\b",
    re.IGNORECASE,
)
_EXPAND_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with",
    "by", "from", "as", "is", "are", "was", "were", "be", "been", "being", "have", "has",
    "had", "do", "does", "did", "will", "would", "could", "should", "may", "might", "can",
    "this", "that", "these", "those", "it", "its", "they", "them", "their", "he", "him",
    "his", "she", "her", "we", "our", "you", "your", "also", "however", "although", "while",
    "there", "here", "when", "where", "which", "who", "whom", "what", "why", "how", "more",
    "most", "some", "many", "several", "various", "other", "another", "each", "every", "both",
    "after", "before", "during", "between", "through", "into", "over", "under", "about",
    "according", "reported", "stated", "noted", "said", "says", "including", "offers", "offer",
}


@dataclass
class SentenceItem:
    sent_id: int
    text: str
    char_start: int
    char_end: int
    page: Optional[int] = None


def _tokenize_bm25(text: str) -> List[str]:
    return _WORD_RE.findall(text.lower())


def normalize_markdown_for_splitting(text: str) -> str:
    """Chuẩn hóa Markdown & gạch đầu dòng trước khi đưa vào spaCy tách câu."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    cleaned_blocks: List[str] = []
    for raw_block in re.split(r"\n\s*\n+", text):
        cleaned_lines: List[str] = []
        for raw_line in raw_block.split("\n"):
            line = raw_line.strip()
            if not line or re.fullmatch(r"[-*_•▪◦\s]+", line):
                continue
            line = _MD_HEADING_RE.sub("", line)
            line = _MD_BULLET_RE.sub("", line)
            line = _MD_TRAILING_BULLET_RE.sub("", line)
            line = _MD_BOLD_RE.sub(lambda m: m.group(1) or m.group(2) or "", line)
            line = _MD_INLINE_CODE_RE.sub(r"\1", line)
            line = re.sub(r"\s+", " ", line).strip()
            if line:
                cleaned_lines.append(line)
        if not cleaned_lines:
            continue

        # Nếu nhiều dòng gạch đầu dòng không có dấu chấm cuối câu, thêm dấu tách nhẹ để spaCy không dính câu
        merged_lines: List[str] = []
        for idx, line in enumerate(cleaned_lines):
            if idx < len(cleaned_lines) - 1 and not line.endswith((".", "!", "?", ":", ";")):
                next_line = cleaned_lines[idx + 1]
                if next_line and next_line[0].isupper() and len(line.split()) >= 4:
                    merged_lines.append(line + "\n")
                else:
                    merged_lines.append(line + " ")
            else:
                merged_lines.append(line + " ")
        block_text = "".join(merged_lines).strip()
        if block_text:
            cleaned_blocks.append(block_text)

    return "\n\n".join(cleaned_blocks)


def _extract_anchor_terms(prev_sentence: str, max_terms: int = 5) -> List[str]:
    """Trích nhanh các thực thể/danh từ riêng và số liệu chính từ câu trước."""
    if not prev_sentence:
        return []
    anchors: List[str] = []
    seen = set()

    # Ưu tiên cụm viết hoa (tên riêng, tổ chức, địa danh) và từ viết tắt (NASA, Q3, EV)
    for m in re.finditer(r"\b(?:[A-Z][A-Za-z0-9]+(?:\s+[A-Z][A-Za-z0-9]+){0,2}|[A-Z]{2,}[0-9]*)\b", prev_sentence):
        phrase = m.group(0).strip()
        low = phrase.lower()
        if low in _EXPAND_STOPWORDS:
            continue
        if low not in seen:
            seen.add(low)
            anchors.append(phrase)
            if len(anchors) >= max_terms:
                return anchors

    # Bổ sung số liệu hoặc từ khóa dài mang nghĩa nếu chưa đủ
    for tok in re.findall(r"\b[A-Za-z0-9][A-Za-z0-9'$-]{2,}\b", prev_sentence):
        low = tok.lower()
        if low in _EXPAND_STOPWORDS or low in seen:
            continue
        if any(ch.isdigit() for ch in tok) or len(low) >= 6:
            seen.add(low)
            anchors.append(tok)
            if len(anchors) >= max_terms:
                break
    return anchors


def build_bm25_query(
    sentence: str,
    prev_sentence: Optional[str] = None,
    enable_expansion: bool = True,
) -> Tuple[str, List[str]]:
    """Mở rộng truy vấn cục bộ cho BM25 khi câu ngắn hoặc chứa đại từ tham chiếu."""
    if not enable_expansion or not prev_sentence:
        return sentence, []

    words = sentence.split()
    needs_expansion = (len(words) <= 12) or bool(_COREF_TRIGGER_RE.search(sentence))
    if not needs_expansion:
        return sentence, []

    cur_tokens = set(_tokenize_bm25(sentence))
    raw_anchors = _extract_anchor_terms(prev_sentence, max_terms=5)
    added: List[str] = []
    for term in raw_anchors:
        term_toks = _tokenize_bm25(term)
        if term_toks and not all(t in cur_tokens for t in term_toks):
            added.append(term)
        if len(added) >= 4:
            break

    if not added:
        return sentence, []
    return f"{sentence} {' '.join(added)}", added


def apply_platt_calibration(
    prob: Optional[float],
    task_type: str,
    model_key: str,
    calibration_params: Optional[Dict[str, Any]],
) -> Optional[float]:
    if prob is None or not calibration_params:
        return prob
    per_task = calibration_params.get("per_task") or {}
    task_cfg = per_task.get(task_type) or {}
    params = task_cfg.get(model_key)
    if not isinstance(params, dict):
        return prob

    a = float(params.get("a", 1.0))
    b = float(params.get("b", 0.0))
    use_logit = bool(params.get("use_logit", True))

    p_clamped = min(1.0 - 1e-6, max(1e-6, float(prob)))
    x = math.log(p_clamped / (1.0 - p_clamped)) if use_logit else p_clamped
    z = max(-40.0, min(40.0, a * x + b))
    cal = 1.0 / (1.0 + math.exp(-z))
    return round(float(cal), 4)


def compute_soft_gate_floor(sent_threshold: float) -> float:
    """Tính biên dưới động của vùng lấp lửng (Soft Gating) phù hợp cho cả 3 tác vụ."""
    return round(
        max(0.03, min(config.SOFT_GATE_MAX_FLOOR, sent_threshold * config.SOFT_GATE_RATIO)),
        4,
    )


class SimpleBM25:
    def __init__(self, corpus: List[List[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus)
        self.doc_len = [len(doc) for doc in corpus]
        self.avgdl = sum(self.doc_len) / max(1, self.corpus_size)
        self.doc_freqs: List[Counter] = []
        df: Counter = Counter()
        for doc in corpus:
            freq = Counter(doc)
            self.doc_freqs.append(freq)
            for term in freq:
                df[term] += 1
        self.idf: Dict[str, float] = {}
        for term, n_q in df.items():
            val = math.log(1.0 + (self.corpus_size - n_q + 0.5) / (n_q + 0.5))
            self.idf[term] = max(0.0, val)

    def get_scores(self, query_tokens: List[str]) -> List[float]:
        scores = [0.0] * self.corpus_size
        if not query_tokens or self.corpus_size == 0:
            return scores
        for i in range(self.corpus_size):
            dl = self.doc_len[i]
            if dl == 0:
                continue
            freqs = self.doc_freqs[i]
            norm = self.k1 * (1.0 - self.b + self.b * (dl / max(1e-9, self.avgdl)))
            score = 0.0
            for q in query_tokens:
                f = freqs.get(q, 0)
                if f > 0:
                    score += self.idf.get(q, 0.0) * (f * (self.k1 + 1.0)) / (f + norm)
            scores[i] = score
        return scores


class SentenceSplitter:
    """Tách câu dùng spaCy en_core_web_sm kèm chuẩn hóa Markdown đầu vào."""

    def __init__(self) -> None:
        self.nlp = None
        try:
            import spacy

            self.nlp = spacy.load(
                "en_core_web_sm",
                disable=["ner", "lemmatizer", "tagger", "attribute_ruler"],
            )
            logger.info("Đã nạp spaCy en_core_web_sm cho bước tách câu.")
        except Exception as exc:
            logger.warning("Không nạp được spaCy (%s) -> dùng bộ tách câu regex dự phòng.", exc)

    def _clean_sentence_fragment(self, seg: str) -> str:
        s = seg.strip()
        if not s:
            return ""
        s = _MD_BULLET_RE.sub("", s)
        s = _MD_TRAILING_BULLET_RE.sub("", s)
        s = re.sub(r"\s+", " ", s).strip()
        # Bỏ các mảnh chỉ toàn ký tự dấu câu / Markdown không chứa chữ hoặc số
        if not any(ch.isalnum() for ch in s):
            return ""
        return s

    def split(
        self,
        text: str,
        page: Optional[int] = None,
        start_id: int = 0,
        clean_markdown: bool = config.ENABLE_MARKDOWN_CLEAN,
    ) -> List[SentenceItem]:
        if not text or not text.strip():
            return []

        work_text = normalize_markdown_for_splitting(text) if clean_markdown else text
        if not work_text.strip():
            return []

        items: List[SentenceItem] = []
        idx = start_id

        if self.nlp is not None:
            pos = 0
            for block in re.split(r"(\n+)", work_text):
                if not block.strip():
                    pos += len(block)
                    continue
                doc = self.nlp(block)
                for sent in doc.sents:
                    raw = block[sent.start_char : sent.end_char]
                    cleaned = self._clean_sentence_fragment(raw)
                    if not cleaned:
                        continue
                    lead_trim = len(raw) - len(raw.lstrip())
                    trail_trim = len(raw) - len(raw.rstrip())
                    items.append(
                        SentenceItem(
                            sent_id=idx,
                            text=cleaned,
                            char_start=pos + sent.start_char + lead_trim,
                            char_end=pos + sent.end_char - trail_trim,
                            page=page,
                        )
                    )
                    idx += 1
                pos += len(block)
            return items

        pos = 0
        for part in re.split(r"(\n+)", work_text):
            if not part.strip():
                pos += len(part)
                continue
            cursor = 0
            for m in _SENT_SPLIT_RE.finditer(part):
                seg = part[cursor : m.start()]
                cleaned = self._clean_sentence_fragment(seg)
                if cleaned:
                    lead = len(seg) - len(seg.lstrip())
                    trail = len(seg) - len(seg.rstrip())
                    items.append(
                        SentenceItem(
                            sent_id=idx,
                            text=cleaned,
                            char_start=pos + cursor + lead,
                            char_end=pos + m.start() - trail,
                            page=page,
                        )
                    )
                    idx += 1
                cursor = m.end()
            tail = part[cursor:]
            cleaned = self._clean_sentence_fragment(tail)
            if cleaned:
                lead = len(tail) - len(tail.lstrip())
                trail = len(tail) - len(tail.rstrip())
                items.append(
                    SentenceItem(
                        sent_id=idx,
                        text=cleaned,
                        char_start=pos + cursor + lead,
                        char_end=pos + len(part) - trail,
                        page=page,
                    )
                )
                idx += 1
            pos += len(part)
        return items


def chunk_source_text(context: str, task_type: str, target_words: int = 110) -> List[str]:
    text = (context or "").strip()
    if not text:
        return []

    if task_type == "Data2txt" and " | " in text and "\n\n" not in text:
        fields = [f.strip() for f in text.split(" | ") if f.strip()]
        chunks: List[str] = []
        buf: List[str] = []
        buf_words = 0
        for field in fields:
            w = len(field.split())
            if buf and buf_words + w > target_words:
                chunks.append(" | ".join(buf))
                buf = [field]
                buf_words = w
            else:
                buf.append(field)
                buf_words += w
        if buf:
            chunks.append(" | ".join(buf))
        return chunks

    raw_paras = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
    if len(raw_paras) == 1 and "\n" in raw_paras[0]:
        raw_paras = [p.strip() for p in raw_paras[0].split("\n") if p.strip()]

    chunks = []
    for para in raw_paras:
        words = para.split()
        if len(words) <= int(target_words * 1.4):
            chunks.append(para)
        else:
            sub_sents = [s.strip() for s in _SENT_SPLIT_RE.split(para) if s.strip()]
            buf = []
            buf_words = 0
            for s in sub_sents:
                w = len(s.split())
                if buf and buf_words + w > target_words:
                    chunks.append(" ".join(buf))
                    buf = [s]
                    buf_words = w
                else:
                    buf.append(s)
                    buf_words += w
            if buf:
                chunks.append(" ".join(buf))

    return chunks if chunks else [text]


def retrieve_bm25_evidence(
    chunks: List[str],
    bm25: SimpleBM25,
    query_text: str,
    max_context_words: int = 340,
    top_display: int = 3,
) -> Tuple[str, List[Dict[str, Any]]]:
    if not chunks:
        return "", []

    q_tokens = _tokenize_bm25(query_text)
    scores = bm25.get_scores(q_tokens)
    ranked_indices = sorted(range(len(chunks)), key=lambda i: (-scores[i], i))

    selected_indices: List[int] = []
    word_budget = 0
    for idx in ranked_indices:
        w = len(chunks[idx].split())
        if not selected_indices or (word_budget + w <= max_context_words):
            selected_indices.append(idx)
            word_budget += w
        if word_budget >= max_context_words:
            break

    ordered_for_model = sorted(selected_indices)
    compressed_context = "\n\n".join(chunks[i] for i in ordered_for_model)

    evidences: List[Dict[str, Any]] = []
    for rank_i, idx in enumerate(ranked_indices[:top_display], start=1):
        evidences.append(
            {
                "rank": rank_i,
                "bm25_score": round(float(scores[idx]), 2),
                "text": chunks[idx],
            }
        )
    return compressed_context, evidences


def merge_token_spans(
    sentence: str,
    token_probs: List[List[Any]],
    token_threshold: float,
    gap_bridge: int = config.GAP_BRIDGE_CHARS,
) -> List[Dict[str, Any]]:
    active = [
        (int(s), int(e), float(p))
        for s, e, p in token_probs
        if float(p) >= token_threshold and int(e) > int(s)
    ]
    if not active:
        return []
    active.sort(key=lambda x: (x[0], x[1]))

    groups: List[List[Tuple[int, int, float]]] = [[active[0]]]
    for s, e, p in active[1:]:
        prev_s, prev_e, _ = groups[-1][-1]
        gap = s - prev_e
        if gap <= gap_bridge or (gap > 0 and sentence[prev_e:s].isspace()):
            groups[-1].append((s, e, p))
        else:
            groups.append([(s, e, p)])

    spans: List[Dict[str, Any]] = []
    for grp in groups:
        s = grp[0][0]
        e = max(item[1] for item in grp)
        avg_score = sum(item[2] for item in grp) / len(grp)
        max_score = max(item[2] for item in grp)
        raw_sub = sentence[s:e]
        stripped = raw_sub.strip()
        if not stripped or not any(ch.isalnum() for ch in stripped):
            continue
        lead = len(raw_sub) - len(raw_sub.lstrip())
        trail = len(raw_sub) - len(raw_sub.rstrip())
        ns, ne = s + lead, e - trail
        if ne > ns:
            spans.append(
                {
                    "start": ns,
                    "end": ne,
                    "text": sentence[ns:ne],
                    "score": round(float(avg_score), 4),
                    "max_score": round(float(max_score), 4),
                }
            )
    return spans


class HallucinationPipeline:
    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.splitter = SentenceSplitter()

        self.deberta_sent_tok = None
        self.deberta_sent_model = None
        self.bert_tok = None
        self.bert_model = None
        self.deberta_token_tok = None
        self.deberta_token_model = None
        self.model_paths: Dict[str, Optional[str]] = {}

        self.mode_defaults = config.load_tuned_mode_defaults()
        self.defaults = config.load_tuned_defaults()
        self.calibration_params = config.load_calibration_params()

    def load_models(self) -> None:
        deb_dir = config.resolve_model_dir("deberta_sentence")
        self.model_paths["deberta_sentence"] = str(deb_dir) if deb_dir else None
        if deb_dir:
            logger.info("Đang nạp DeBERTa Sentence từ: %s", deb_dir)
            self.deberta_sent_tok = AutoTokenizer.from_pretrained(str(deb_dir))
            self.deberta_sent_model = (
                AutoModelForSequenceClassification.from_pretrained(str(deb_dir), **_DTYPE_FP32_KW)
                .float()
                .to(self.device)
                .eval()
            )
        else:
            logger.warning("Không tìm thấy mô hình DeBERTa Sentence.")

        bert_dir = config.resolve_model_dir("bert")
        self.model_paths["bert"] = str(bert_dir) if bert_dir else None
        if bert_dir:
            logger.info("Đang nạp BERT Baseline từ: %s", bert_dir)
            self.bert_tok = AutoTokenizer.from_pretrained(str(bert_dir))
            self.bert_model = (
                AutoModelForSequenceClassification.from_pretrained(str(bert_dir))
                .float()
                .to(self.device)
                .eval()
            )
        else:
            logger.warning("Không tìm thấy mô hình BERT Baseline.")

        tok_dir = config.resolve_model_dir("deberta_token")
        self.model_paths["deberta_token"] = str(tok_dir) if tok_dir else None
        if tok_dir:
            logger.info("Đang nạp DeBERTa Token từ: %s", tok_dir)
            self.deberta_token_tok = AutoTokenizer.from_pretrained(str(tok_dir), use_fast=True)
            self.deberta_token_model = (
                AutoModelForTokenClassification.from_pretrained(str(tok_dir), **_DTYPE_FP32_KW)
                .float()
                .to(self.device)
                .eval()
            )
        else:
            logger.warning("Không tìm thấy mô hình DeBERTa Token.")

        self.mode_defaults = config.load_tuned_mode_defaults()
        self.defaults = config.load_tuned_defaults()
        self.calibration_params = config.load_calibration_params()
        if self.calibration_params:
            logger.info("Đã nạp hiệu chỉnh xác suất Platt Scaling từ: %s", self.calibration_params.get("_path"))

    @property
    def available_models(self) -> Dict[str, bool]:
        return {
            "bert": self.bert_model is not None,
            "deberta_sentence": self.deberta_sent_model is not None,
            "deberta_token": self.deberta_token_model is not None,
        }

    def _predict_deberta_sentence(
        self,
        bm25_contexts: List[str],
        sentences: List[str],
        task_type: str,
    ) -> List[Optional[float]]:
        if self.deberta_sent_model is None or self.deberta_sent_tok is None:
            return [None] * len(sentences)

        prefixed = [
            f"[TASK: {task_type}] {ctx}" if config.USE_TASK_PREFIX else ctx
            for ctx in bm25_contexts
        ]
        probs: List[Optional[float]] = []
        with torch.inference_mode():
            for i in range(0, len(sentences), config.BATCH_SIZE):
                enc = self.deberta_sent_tok(
                    prefixed[i : i + config.BATCH_SIZE],
                    sentences[i : i + config.BATCH_SIZE],
                    truncation="only_first",
                    max_length=config.MAX_LEN,
                    padding=True,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                logits = self.deberta_sent_model(**enc).logits.float()
                p = torch.softmax(logits, dim=-1)[:, 1].cpu().tolist()
                probs.extend([round(float(x), 4) for x in p])
        return probs

    def _predict_bert_sentence(
        self,
        raw_context: str,
        sentences: List[str],
    ) -> List[Optional[float]]:
        if self.bert_model is None or self.bert_tok is None:
            return [None] * len(sentences)

        raw_list = [raw_context] * len(sentences)
        probs: List[Optional[float]] = []
        with torch.inference_mode():
            for i in range(0, len(sentences), config.BATCH_SIZE):
                enc = self.bert_tok(
                    sentences[i : i + config.BATCH_SIZE],
                    raw_list[i : i + config.BATCH_SIZE],
                    truncation="only_second",
                    max_length=config.MAX_LEN,
                    padding=True,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                logits = self.bert_model(**enc).logits.float()
                p = torch.softmax(logits, dim=-1)[:, 1].cpu().tolist()
                probs.extend([round(float(x), 4) for x in p])
        return probs

    def _predict_token_probs_single(
        self,
        bm25_context: str,
        sentence: str,
        task_type: str,
    ) -> List[List[Any]]:
        """Trả về danh sách [char_start, char_end, prob] trên phần sentence (prob >= 0.15)."""
        if self.deberta_token_model is None or self.deberta_token_tok is None:
            return []

        if config.TOKEN_INPUT_ORDER == "sentence_first":
            first, second, trunc_mode, target_seq_id = sentence, bm25_context, "only_second", 0
        else:
            ctx = f"[TASK: {task_type}] {bm25_context}" if config.USE_TASK_PREFIX else bm25_context
            first, second, trunc_mode, target_seq_id = ctx, sentence, "only_first", 1

        enc = self.deberta_token_tok(
            first,
            second,
            truncation=trunc_mode,
            max_length=config.MAX_LEN,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        seq_ids = enc.sequence_ids(0)
        offsets = enc.pop("offset_mapping")[0].tolist()
        enc = {k: v.to(self.device) for k, v in enc.items()}

        with torch.inference_mode():
            logits = self.deberta_token_model(**enc).logits[0].float()
            probs = torch.softmax(logits, dim=-1)
            if probs.shape[-1] == 2:
                hallu_probs = probs[:, 1].cpu().tolist()
            else:
                hallu_probs = (1.0 - probs[:, 0]).cpu().tolist()

        token_entries: List[List[Any]] = []
        sent_len = len(sentence)
        for sid, (cs, ce), prob in zip(seq_ids, offsets, hallu_probs):
            if sid != target_seq_id:
                continue
            cs, ce = int(cs), int(ce)
            if ce <= cs or cs < 0 or ce > sent_len:
                continue
            sub = sentence[cs:ce]
            if not sub.strip() or not any(ch.isalnum() for ch in sub):
                continue
            lead = len(sub) - len(sub.lstrip())
            trail = len(sub) - len(sub.rstrip())
            ns, ne = cs + lead, ce - trail
            if ne > ns and prob >= config.MIN_TOKEN_PROB_RETURN:
                token_entries.append([ns, ne, round(float(prob), 4)])
        return token_entries

    def analyze_sentences(
        self,
        context: str,
        sentence_items: List[SentenceItem],
        task_type: str = "Summary",
        mode: str = config.DEFAULT_MODE,
        alpha: float = 1.0,
        sent_threshold: float = 0.10,
        token_threshold: float = 0.45,
        prefetch_all_spans: bool = True,
        query_expansion: bool = config.ENABLE_BM25_QUERY_EXPANSION,
        soft_gating: bool = config.ENABLE_SOFT_GATING,
        soft_gate_token_threshold: float = config.SOFT_GATE_TOKEN_THRESHOLD,
        use_calibration: bool = False,
    ) -> List[Dict[str, Any]]:
        if not sentence_items:
            return []

        if not any([self.deberta_sent_model, self.bert_model]):
            raise RuntimeError("Chưa nạp được mô hình Giai đoạn 1 nào.")

        chunks = chunk_source_text(context, task_type=task_type)
        bm25 = SimpleBM25([_tokenize_bm25(c) for c in chunks])

        bm25_contexts: List[str] = []
        evidences_per_sent: List[List[Dict[str, Any]]] = []
        expanded_terms_per_sent: List[List[str]] = []
        sentences_text = [item.text for item in sentence_items]

        for idx, s_text in enumerate(sentences_text):
            prev_text = sentences_text[idx - 1] if idx > 0 else None
            # Chỉ mở rộng câu trước nếu cùng trang với PDF
            if idx > 0 and sentence_items[idx].page != sentence_items[idx - 1].page:
                prev_text = None
            q_text, added_terms = build_bm25_query(
                s_text,
                prev_sentence=prev_text,
                enable_expansion=query_expansion,
            )
            comp_ctx, evs = retrieve_bm25_evidence(chunks, bm25, q_text)
            bm25_contexts.append(comp_ctx)
            evidences_per_sent.append(evs)
            expanded_terms_per_sent.append(added_terms)

        # Với PDF dài, chỉ chạy nhánh Stage 1 thực sự cần để tăng tốc khi dùng DeBERTa đơn lẻ;
        # với văn bản ngắn, chạy cả 2 nhánh để chuyển đổi mode/tooltip tức thì.
        run_all_stage1 = prefetch_all_spans and len(sentence_items) <= 25
        need_deb = run_all_stage1 or mode in ("deberta", "ensemble") or self.bert_model is None
        need_bert = run_all_stage1 or mode in ("bert", "ensemble") or self.deberta_sent_model is None

        deb_probs = (
            self._predict_deberta_sentence(bm25_contexts, sentences_text, task_type)
            if need_deb
            else [None] * len(sentences_text)
        )
        bert_probs = (
            self._predict_bert_sentence(context, sentences_text)
            if need_bert
            else [None] * len(sentences_text)
        )

        cal_active = bool(use_calibration and self.calibration_params)
        soft_floor = compute_soft_gate_floor(sent_threshold)

        results: List[Dict[str, Any]] = []
        for idx, item in enumerate(sentence_items):
            raw_deb = deb_probs[idx]
            raw_bert = bert_probs[idx]
            raw_ens: Optional[float] = (
                round(alpha * raw_deb + (1.0 - alpha) * raw_bert, 4)
                if (raw_deb is not None and raw_bert is not None)
                else None
            )

            if cal_active:
                p_deb = apply_platt_calibration(raw_deb, task_type, "deberta", self.calibration_params)
                p_bert = apply_platt_calibration(raw_bert, task_type, "bert", self.calibration_params)
                p_ens = (
                    apply_platt_calibration(raw_ens, task_type, "ensemble", self.calibration_params)
                    if raw_ens is not None
                    else None
                )
            else:
                p_deb, p_bert, p_ens = raw_deb, raw_bert, raw_ens

            if mode == "ensemble" and p_ens is not None:
                active_score = p_ens
            elif mode == "deberta" and p_deb is not None:
                active_score = p_deb
            elif mode == "bert" and p_bert is not None:
                active_score = p_bert
            else:
                active_score = p_deb if p_deb is not None else (p_bert if p_bert is not None else 0.0)

            hard_hallu = active_score >= sent_threshold
            in_soft_zone = soft_gating and (not hard_hallu) and (active_score >= soft_floor)

            max_branch_p = max([p for p in (p_deb, p_bert, p_ens) if p is not None], default=0.0)
            should_run_token = self.deberta_token_model is not None and (
                hard_hallu
                or in_soft_zone
                or (prefetch_all_spans and (len(sentence_items) <= 25 or max_branch_p >= soft_floor))
                or (not prefetch_all_spans and max_branch_p >= min(sent_threshold, soft_floor))
            )

            token_probs: List[List[Any]] = []
            if should_run_token:
                token_probs = self._predict_token_probs_single(bm25_contexts[idx], item.text, task_type)

            max_token_prob = max((float(tp[2]) for tp in token_probs), default=0.0)
            soft_gated = bool(
                in_soft_zone
                and token_probs
                and max_token_prob >= soft_gate_token_threshold
            )
            is_hallu = bool(hard_hallu or soft_gated)

            effective_tok_th = soft_gate_token_threshold if (soft_gated and not hard_hallu) else token_threshold
            spans = (
                merge_token_spans(item.text, token_probs, effective_tok_th)
                if is_hallu and token_probs
                else []
            )
            if soft_gated and not hard_hallu and not spans:
                soft_gated = False
                is_hallu = False

            row: Dict[str, Any] = {
                "sent_id": item.sent_id,
                "text": item.text,
                "char_start": item.char_start,
                "char_end": item.char_end,
                "probs": {
                    "deberta": p_deb,
                    "bert": p_bert,
                    "ensemble": p_ens,
                },
                "raw_probs": {
                    "deberta": raw_deb,
                    "bert": raw_bert,
                    "ensemble": raw_ens,
                },
                "calibrated": cal_active,
                "is_hallucinated": is_hallu,
                "soft_gated": soft_gated,
                "max_token_prob": round(float(max_token_prob), 4),
                "spans": spans,
                "token_probs": token_probs,
                "bm25_evidences": evidences_per_sent[idx],
                "bm25_expanded_terms": expanded_terms_per_sent[idx],
            }
            if item.page is not None:
                row["page"] = item.page
            results.append(row)

        return results
