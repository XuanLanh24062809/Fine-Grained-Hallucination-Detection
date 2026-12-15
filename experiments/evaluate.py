#!/usr/bin/env python3
"""
Đánh giá tổng hợp Hệ thống Phát hiện Ảo giác 2 Giai đoạn trên RAGTruth

  1. Giai đoạn 1 (Sentence-level):
     - Chấm độc lập BERT-base Baseline và DeBERTa-v3-NLI + BM25.
     - Dò trọng số Ensemble alpha và ngưỡng tối ưu (toàn cục & theo từng task_type) trên Val:
         p_ens = alpha * p_deberta + (1 - alpha) * p_bert
     - Báo cáo Binary Macro-F1, Hallucination Recall, Precision, Hallu F1, PR-AUC tách theo QA / Summary / Data2txt.
  2. Giai đoạn 2 (Token-level Span Detection & End-to-End 2-Stage Pipeline):
     - Chấm chế độ Oracle trên các câu ảo giác thật và chế độ Standalone không lọc Giai đoạn 1.
     - Ghép End-to-End: Câu nào Giai đoạn 1 dự đoán Grounded (0) -> ép span = [];
       câu dự đoán Hallucinated (1) -> lấy span từ mô hình mức token (dò ngưỡng token tối ưu trên Valid).
     - Báo cáo Binary Macro-F1, Hallucination Recall, Span-level F1 (Char & IoU>=0.5), Mean IoU.
  3. Xuất các bảng CSV/JSON và mẫu phân tích lỗi.

"""

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


TASKS = ["QA", "Summary", "Data2txt"]

def merge_spans(spans: List[Tuple[int, int]], gap: int = 0) -> List[Tuple[int, int]]:
    clean = sorted((int(s), int(e)) for s, e in spans if int(e) > int(s))
    if not clean:
        return []
    merged = [list(clean[0])]
    for s, e in clean[1:]:
        if s <= merged[-1][1] + gap:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def parse_local_spans(raw, text_len: Optional[int] = None) -> List[Tuple[int, int]]:
    """Chuẩn hóa cột tọa độ span từ nhiều định dạng về [(start, end), ...]."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return []
    if isinstance(raw, str):
        raw = raw.strip()
        if not raw or raw == "[]":
            return []
        try:
            raw = json.loads(raw)
        except Exception:
            return []
    if not isinstance(raw, (list, tuple)):
        return []

    spans = []
    for item in raw:
        s, e = None, None
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            s, e = int(item[0]), int(item[1])
        elif isinstance(item, dict):
            if "start" in item and "end" in item:
                s, e = int(item["start"]), int(item["end"])
            elif "start_idx" in item and "end_idx" in item:
                s, e = int(item["start_idx"]), int(item["end_idx"])
        if s is not None and e is not None:
            if text_len is not None:
                s = max(0, min(s, text_len))
                e = max(0, min(e, text_len))
            if e > s:
                spans.append((s, e))
    return merge_spans(spans, gap=0)


def probs_to_spans(
    token_probs: List[Tuple[int, int, float]], threshold: float, gap_bridge: int = 2
) -> List[Tuple[int, int]]:
    raw = [(int(s), int(e)) for s, e, p in token_probs if float(p) >= threshold]
    return merge_spans(raw, gap=gap_bridge)


def spans_to_char_set(spans: List[Tuple[int, int]]) -> set:
    chars = set()
    for s, e in spans:
        chars.update(range(s, e))
    return chars


def span_iou(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def evaluate_sentence_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: Optional[np.ndarray] = None
) -> Dict[str, float]:
    res = {
        "n_samples": int(len(y_true)),
        "n_hallu_true": int(np.sum(y_true == 1)),
        "n_hallu_pred": int(np.sum(y_pred == 1)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "hallu_recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "hallu_prec": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "hallu_f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
    }
    if y_prob is not None and len(np.unique(y_true)) == 2:
        res["pr_auc"] = float(average_precision_score(y_true, y_prob))
        res["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    else:
        res["pr_auc"] = float("nan")
        res["roc_auc"] = float("nan")
    return res


def evaluate_span_metrics(
    gold_list: List[List[Tuple[int, int]]],
    pred_list: List[List[Tuple[int, int]]],
    iou_match_th: float = 0.5,
) -> Dict[str, float]:
    """
    Chỉ số định vị ảo giác mức span:
      - char_span_f1 / char_prec / char_rec: Micro-F1 theo tập ký tự chuẩn RAGTruth.
      - mean_iou_hallu: IoU trung bình trên các câu có nhãn ảo giác thật (gold != []).
      - mean_iou_all: IoU trung bình trên toàn bộ câu (cả gold=[] và pred=[] tính IoU=1.0).
      - span_f1_iou05: Span-level F1 khớp 1-1 với ngưỡng IoU >= 0.5.
    """
    total_inter = 0
    total_pred_c = 0
    total_gold_c = 0
    ious_hallu = []
    ious_all = []
    matched_spans = 0
    total_pred_spans = 0
    total_gold_spans = 0

    for g_spans, p_spans in zip(gold_list, pred_list):
        g_set = spans_to_char_set(g_spans)
        p_set = spans_to_char_set(p_spans)
        inter = len(g_set & p_set)
        union = len(g_set | p_set)

        total_inter += inter
        total_pred_c += len(p_set)
        total_gold_c += len(g_set)

        if union == 0:
            ious_all.append(1.0)
        else:
            val_iou = inter / union
            ious_all.append(val_iou)
            if len(g_set) > 0:
                ious_hallu.append(val_iou)

        total_gold_spans += len(g_spans)
        total_pred_spans += len(p_spans)
        used_g = set()
        for ps in p_spans:
            best_j, best_v = -1, 0.0
            for j, gs in enumerate(g_spans):
                if j in used_g:
                    continue
                v = span_iou(ps, gs)
                if v > best_v:
                    best_v, best_j = v, j
            if best_v >= iou_match_th and best_j >= 0:
                used_g.add(best_j)
                matched_spans += 1

    char_p = total_inter / total_pred_c if total_pred_c > 0 else 0.0
    char_r = total_inter / total_gold_c if total_gold_c > 0 else 0.0
    char_f1 = (2 * char_p * char_r / (char_p + char_r)) if (char_p + char_r) > 0 else 0.0

    sp_p = matched_spans / total_pred_spans if total_pred_spans > 0 else 0.0
    sp_r = matched_spans / total_gold_spans if total_gold_spans > 0 else 0.0
    sp_f1 = (2 * sp_p * sp_r / (sp_p + sp_r)) if (sp_p + sp_r) > 0 else 0.0

    return {
        "char_span_f1": float(char_f1),
        "char_prec": float(char_p),
        "char_rec": float(char_r),
        "mean_iou_hallu": float(np.mean(ious_hallu)) if ious_hallu else 0.0,
        "mean_iou_all": float(np.mean(ious_all)) if ious_all else 0.0,
        "span_f1_iou05": float(sp_f1),
    }


def tune_threshold(y_true: np.ndarray, probs: np.ndarray) -> Tuple[float, float]:
    best_th, best_f1 = 0.50, -1.0
    for th in np.arange(0.10, 0.91, 0.01):
        score = f1_score(y_true, (probs >= th).astype(int), average="macro", zero_division=0)
        if score > best_f1:
            best_f1, best_th = float(score), float(th)
    return round(best_th, 4), best_f1


def tune_per_task_thresholds(
    df: pd.DataFrame, y_true: np.ndarray, probs: np.ndarray
) -> Dict[str, float]:
    out = {}
    for task in TASKS:
        mask = (df["task_type"] == task).values
        if mask.sum() == 0:
            continue
        th, _ = tune_threshold(y_true[mask], probs[mask])
        out[task] = th
    return out


def tune_ensemble_global(
    y_true: np.ndarray, bert_probs: np.ndarray, deb_probs: np.ndarray
) -> Tuple[float, float, float]:
    """Dò trọng số DeBERTa và ngưỡng chung trên Valid."""
    best_alpha, best_th, best_f1 = 0.50, 0.50, -1.0
    for alpha in np.arange(0.0, 1.01, 0.05):
        ens = alpha * deb_probs + (1.0 - alpha) * bert_probs
        th, score = tune_threshold(y_true, ens)
        if score > best_f1:
            best_f1 = score
            best_alpha = float(alpha)
            best_th = th
    return round(best_alpha, 4), round(best_th, 4), best_f1


def tune_ensemble_per_task(
    df: pd.DataFrame, y_true: np.ndarray, bert_probs: np.ndarray, deb_probs: np.ndarray
) -> Dict[str, Dict[str, float]]:
    """Dò riêng (alpha_task, th_task) cho từng tác vụ trên Valid."""
    params = {}
    for task in TASKS:
        mask = (df["task_type"] == task).values
        if mask.sum() == 0:
            continue
        alpha, th, val_f1 = tune_ensemble_global(
            y_true[mask], bert_probs[mask], deb_probs[mask]
        )
        params[task] = {"alpha": alpha, "threshold": th, "val_macro_f1": round(val_f1, 4)}
    return params


def apply_per_task_predictions(
    df: pd.DataFrame,
    probs: np.ndarray,
    task_thresholds: Dict[str, float],
    default_th: float = 0.50,
) -> np.ndarray:
    preds = np.zeros(len(df), dtype=int)
    for task in df["task_type"].unique():
        mask = (df["task_type"] == task).values
        th = task_thresholds.get(task, default_th)
        preds[mask] = (probs[mask] >= th).astype(int)
    return preds


def apply_per_task_ensemble(
    df: pd.DataFrame,
    bert_probs: np.ndarray,
    deb_probs: np.ndarray,
    task_params: Dict[str, Dict[str, float]],
    default_alpha: float = 0.7,
    default_th: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    ens_probs = np.zeros(len(df), dtype=float)
    ens_preds = np.zeros(len(df), dtype=int)
    for task in df["task_type"].unique():
        mask = (df["task_type"] == task).values
        p = task_params.get(task, {"alpha": default_alpha, "threshold": default_th})
        alpha, th = p["alpha"], p["threshold"]
        ens_probs[mask] = alpha * deb_probs[mask] + (1.0 - alpha) * bert_probs[mask]
        ens_preds[mask] = (ens_probs[mask] >= th).astype(int)
    return ens_probs, ens_preds


def tune_token_threshold_end2end(
    gold_spans: List[List[Tuple[int, int]]],
    stage1_preds: np.ndarray,
    token_records: List[dict],
    gap_bridge: int = 2,
) -> Tuple[float, Dict[str, float]]:
    """
    Dò ngưỡng mức token tối ưu trên Valid khi ghép cổng lọc Giai đoạn 1.
    """
    best_th, best_f1, best_m = 0.50, -1.0, {}
    for th in np.arange(0.20, 0.86, 0.05):
        gated_preds = [
            probs_to_spans(rec["token_probs"], float(th), gap_bridge) if s1 == 1 else []
            for s1, rec in zip(stage1_preds, token_records)
        ]
        m = evaluate_span_metrics(gold_spans, gated_preds)
        if m["char_span_f1"] > best_f1:
            best_f1, best_th, best_m = m["char_span_f1"], float(th), m
    return round(best_th, 4), best_m

def load_jsonl(path: str) -> List[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def resolve_data_dir(project_dir: str, explicit_data_dir: Optional[str]) -> str:
    if explicit_data_dir and os.path.exists(os.path.join(explicit_data_dir, "val_sent.jsonl")):
        return explicit_data_dir
    candidates = [
        os.path.join(project_dir, "processed_data_bm25"),
        os.path.join(project_dir, "processed_data_bm25", "processed_data_bm25"),
        os.path.join(project_dir, "processed_data"),
        "./processed_data_bm25",
        ".",
    ]
    for c in candidates:
        if os.path.exists(os.path.join(c, "val_sent.jsonl")) and os.path.exists(
            os.path.join(c, "test_sent.jsonl")
        ):
            return c
    raise FileNotFoundError(
        "Không tìm thấy val_sent.jsonl và test_sent.jsonl! "
        "Hãy truyền tham số --data_dir trỏ tới thư mục chứa dữ liệu."
    )


def find_file(candidates: List[str]) -> Optional[str]:
    for p in candidates:
        if p and os.path.exists(p):
            return p
    return None


def build_stage1_task_table(
    model_name: str,
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> List[dict]:
    rows = []
    for task in TASKS:
        mask = (df["task_type"] == task).values
        if mask.sum() == 0:
            continue
        m = evaluate_sentence_metrics(y_true[mask], y_pred[mask], y_prob[mask])
        rows.append(
            {
                "Model": model_name,
                "Task": task,
                "N": m["n_samples"],
                "Hallu_True": m["n_hallu_true"],
                "Macro_F1": round(m["macro_f1"], 4),
                "Hallu_Recall": round(m["hallu_recall"], 4),
                "Hallu_Prec": round(m["hallu_prec"], 4),
                "Hallu_F1": round(m["hallu_f1"], 4),
                "PR_AUC": round(m["pr_auc"], 4) if not np.isnan(m["pr_auc"]) else None,
            }
        )
    m_all = evaluate_sentence_metrics(y_true, y_pred, y_prob)
    rows.append(
        {
            "Model": model_name,
            "Task": "OVERALL",
            "N": m_all["n_samples"],
            "Hallu_True": m_all["n_hallu_true"],
            "Macro_F1": round(m_all["macro_f1"], 4),
            "Hallu_Recall": round(m_all["hallu_recall"], 4),
            "Hallu_Prec": round(m_all["hallu_prec"], 4),
            "Hallu_F1": round(m_all["hallu_f1"], 4),
            "PR_AUC": round(m_all["pr_auc"], 4) if not np.isnan(m_all["pr_auc"]) else None,
        }
    )
    return rows


def build_end2end_task_table(
    pipeline_name: str,
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    gold_spans: List[List[Tuple[int, int]]],
    pred_spans: List[List[Tuple[int, int]]],
) -> List[dict]:
    rows = []
    for task in TASKS:
        idx = np.where((df["task_type"] == task).values)[0]
        if len(idx) == 0:
            continue
        ms = evaluate_sentence_metrics(y_true[idx], y_pred[idx])
        mt = evaluate_span_metrics([gold_spans[i] for i in idx], [pred_spans[i] for i in idx])
        rows.append(
            {
                "Pipeline": pipeline_name,
                "Task": task,
                "N": ms["n_samples"],
                "Binary_Macro_F1": round(ms["macro_f1"], 4),
                "Hallu_Recall": round(ms["hallu_recall"], 4),
                "Char_Span_F1": round(mt["char_span_f1"], 4),
                "Span_F1_IoU05": round(mt["span_f1_iou05"], 4),
                "Mean_IoU_Hallu": round(mt["mean_iou_hallu"], 4),
                "Mean_IoU_All": round(mt["mean_iou_all"], 4),
            }
        )
    ms_all = evaluate_sentence_metrics(y_true, y_pred)
    mt_all = evaluate_span_metrics(gold_spans, pred_spans)
    rows.append(
        {
            "Pipeline": pipeline_name,
            "Task": "OVERALL",
            "N": ms_all["n_samples"],
            "Binary_Macro_F1": round(ms_all["macro_f1"], 4),
            "Hallu_Recall": round(ms_all["hallu_recall"], 4),
            "Char_Span_F1": round(mt_all["char_span_f1"], 4),
            "Span_F1_IoU05": round(mt_all["span_f1_iou05"], 4),
            "Mean_IoU_Hallu": round(mt_all["mean_iou_hallu"], 4),
            "Mean_IoU_All": round(mt_all["mean_iou_all"], 4),
        }
    )
    return rows


def collect_error_samples(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    gold_spans: Optional[List[List[Tuple[int, int]]]] = None,
    pred_spans: Optional[List[List[Tuple[int, int]]]] = None,
    max_per_group: int = 10,
) -> dict:

    errors = {"FP": [], "FN": [], "low_iou_spans": []}

    fp_idx = np.where((y_true == 0) & (y_pred == 1))[0]
    fn_idx = np.where((y_true == 1) & (y_pred == 0))[0]

    fp_idx = fp_idx[np.argsort(-y_prob[fp_idx])][:max_per_group]
    fn_idx = fn_idx[np.argsort(y_prob[fn_idx])][:max_per_group]

    for i in fp_idx:
        sent = str(df.loc[i, "sentence"])
        item = {
            "row_idx": int(i),
            "task_type": str(df.loc[i, "task_type"]),
            "prob_hallu": round(float(y_prob[i]), 4),
            "sentence": sent,
        }
        if pred_spans is not None:
            item["pred_span_texts"] = [sent[s:e] for s, e in pred_spans[i]]
        errors["FP"].append(item)

    for i in fn_idx:
        sent = str(df.loc[i, "sentence"])
        item = {
            "row_idx": int(i),
            "task_type": str(df.loc[i, "task_type"]),
            "prob_hallu": round(float(y_prob[i]), 4),
            "sentence": sent,
        }
        if gold_spans is not None:
            item["gold_span_texts"] = [sent[s:e] for s, e in gold_spans[i]]
        errors["FN"].append(item)

    if gold_spans is not None and pred_spans is not None:
        tp_idx = np.where((y_true == 1) & (y_pred == 1))[0]
        scored = []
        for i in tp_idx:
            g_set = spans_to_char_set(gold_spans[i])
            p_set = spans_to_char_set(pred_spans[i])
            union = len(g_set | p_set)
            iou_v = (len(g_set & p_set) / union) if union > 0 else 1.0
            scored.append((iou_v, int(i)))
        scored.sort(key=lambda x: x[0])
        for iou_v, i in scored[:max_per_group]:
            sent = str(df.loc[i, "sentence"])
            errors["low_iou_spans"].append(
                {
                    "row_idx": i,
                    "task_type": str(df.loc[i, "task_type"]),
                    "prob_hallu": round(float(y_prob[i]), 4),
                    "char_iou": round(float(iou_v), 4),
                    "sentence": sent,
                    "gold_span_texts": [sent[s:e] for s, e in gold_spans[i]],
                    "pred_span_texts": [sent[s:e] for s, e in pred_spans[i]],
                }
            )
    return errors


def main():
    parser = argparse.ArgumentParser(
        description="Đánh giá tổng hợp Ensemble mức câu + Token-level Span Detection trên RAGTruth"
    )
    parser.add_argument(
        "--project_dir",
        type=str,
        default="/content/drive/MyDrive/hallucination_project",
        help="Thư mục gốc dự án trên Google Drive hoặc máy cục bộ",
    )
    parser.add_argument("--data_dir", type=str, default=None, help="Thư mục chứa val_sent.jsonl & test_sent.jsonl")
    parser.add_argument("--bert_dir", type=str, default=None, help="Thư mục chứa bert_val_probs.npy & bert_test_probs.npy")
    parser.add_argument("--deberta_dir", type=str, default=None, help="Thư mục chứa deberta_val_probs.npy & deberta_test_probs.npy")
    parser.add_argument("--token_dir", type=str, default=None, help="Thư mục chứa token_val_spans.jsonl & token_test_spans.jsonl")
    parser.add_argument("--out_dir", type=str, default=None, help="Thư mục xuất kết quả báo cáo (CSV/JSON)")
    parser.add_argument("--gap_bridge", type=int, default=2, help="Nối 2 span cách nhau <= gap_bridge ký tự")
    args = parser.parse_args()

    project_dir = args.project_dir
    data_dir = resolve_data_dir(project_dir, args.data_dir)
    out_dir = args.out_dir or os.path.join(project_dir, "outputs", "final_evaluation")
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 88)
    print("ĐÁNH GIÁ TỔNG HỢP HỆ THỐNG PHÁT HIỆN ẢO GIÁC RAGTRUTH (2 GIAI ĐOẠN + ENSEMBLE)")
    print("=" * 88)
    print(f"Thư mục dữ liệu : {data_dir}")
    print(f"Thư mục xuất KQ : {out_dir}")

    # Nạp tập Valid và Test chuẩn
    val_df = pd.read_json(os.path.join(data_dir, "val_sent.jsonl"), lines=True)
    test_df = pd.read_json(os.path.join(data_dir, "test_sent.jsonl"), lines=True)
    y_val = val_df["label"].values.astype(int)
    y_test = test_df["label"].values.astype(int)

    span_col = next((c for c in ["local_spans", "spans", "hallucination_spans"] if c in val_df.columns), None)
    val_gold_spans = (
        [parse_local_spans(sp, len(str(s))) for sp, s in zip(val_df[span_col], val_df["sentence"])]
        if span_col
        else None
    )
    test_gold_spans = (
        [parse_local_spans(sp, len(str(s))) for sp, s in zip(test_df[span_col], test_df["sentence"])]
        if span_col
        else None
    )
    print(
        f"Validation: {len(val_df):,} câu ({y_val.sum():,} ảo giác) | "
        f"Test: {len(test_df):,} câu ({y_test.sum():,} ảo giác)"
    )

    # Tự động dò các file dự đoán
    bert_val_path = find_file(
        [
            os.path.join(args.bert_dir, "bert_val_probs.npy") if args.bert_dir else "",
            os.path.join(project_dir, "outputs", "sent_bert_full", "best_model", "bert_val_probs.npy"),
            os.path.join(project_dir, "bert_val_probs.npy"),
            "./bert_val_probs.npy",
        ]
    )
    bert_test_path = find_file(
        [
            os.path.join(args.bert_dir, "bert_test_probs.npy") if args.bert_dir else "",
            os.path.join(project_dir, "outputs", "sent_bert_full", "best_model", "bert_test_probs.npy"),
            os.path.join(project_dir, "bert_test_probs.npy"),
            "./bert_test_probs.npy",
        ]
    )

    deb_val_path = find_file(
        [
            os.path.join(args.deberta_dir, "deberta_val_probs.npy") if args.deberta_dir else "",
            os.path.join(project_dir, "outputs", "sent_deberta_nli_full", "best_model", "deberta_val_probs.npy"),
            os.path.join(project_dir, "deberta_val_probs.npy"),
            "./deberta_val_probs.npy",
        ]
    )
    deb_test_path = find_file(
        [
            os.path.join(args.deberta_dir, "deberta_test_probs.npy") if args.deberta_dir else "",
            os.path.join(project_dir, "outputs", "sent_deberta_nli_full", "best_model", "deberta_test_probs.npy"),
            os.path.join(project_dir, "deberta_test_probs.npy"),
            "./deberta_test_probs.npy",
        ]
    )

    tok_val_path = find_file(
        [
            os.path.join(args.token_dir, "token_val_spans.jsonl") if args.token_dir else "",
            os.path.join(project_dir, "outputs", "token_deberta_full", "best_model", "token_val_spans.jsonl"),
            os.path.join(project_dir, "token_val_spans.jsonl"),
            "./token_val_spans.jsonl",
        ]
    )
    tok_test_path = find_file(
        [
            os.path.join(args.token_dir, "token_test_spans.jsonl") if args.token_dir else "",
            os.path.join(project_dir, "outputs", "token_deberta_full", "best_model", "token_test_spans.jsonl"),
            os.path.join(project_dir, "token_test_spans.jsonl"),
            "./token_test_spans.jsonl",
        ]
    )

    has_bert = bool(bert_val_path and bert_test_path)
    has_deb = bool(deb_val_path and deb_test_path)
    has_tok = bool(tok_val_path and tok_test_path)

    print("\nTrạng thái các file:")
    print(f"  - BERT Baseline     : {'OK' if has_bert else 'CHƯA CÓ'}")
    print(f"  - DeBERTa-v3-NLI    : {'OK' if has_deb else 'CHƯA CÓ'}")
    print(f"  - Token-level Spans : {'OK' if has_tok else 'CHƯA CÓ'}")

    if not (has_bert or has_deb or has_tok):
        print("\nLỖI: Chưa tìm thấy bất kỳ file dự đoán nào để chấm điểm.")
        sys.exit(1)

    summary = {"data_dir": data_dir, "stage1": {}, "stage2": {}}
    stage1_test_rows = []
    stage1_models_for_gating = {}  # name -> (val_preds, test_preds, test_probs)

    # GIAI ĐOẠN 1: ĐÁNH GIÁ MỨC CÂU & GHÉP ENSEMBLE
    bert_val = bert_test = None
    deb_val = deb_test = None

    if has_bert:
        bert_val = np.load(bert_val_path).astype(float)
        bert_test = np.load(bert_test_path).astype(float)
        assert len(bert_val) == len(val_df), f"Lệch số dòng BERT Val: {len(bert_val)} vs {len(val_df)}"
        assert len(bert_test) == len(test_df), f"Lệch số dòng BERT Test: {len(bert_test)} vs {len(test_df)}"
        assert not np.isnan(bert_val).any() and not np.isnan(bert_test).any(), "Phát hiện NaN trong BERT probs!"

        th_b, val_f1_b = tune_threshold(y_val, bert_val)
        th_b_task = tune_per_task_thresholds(val_df, y_val, bert_val)
        val_pred_b = (bert_val >= th_b).astype(int)
        test_pred_b = (bert_test >= th_b).astype(int)

        stage1_test_rows.extend(build_stage1_task_table("1_BERT_Baseline", test_df, y_test, test_pred_b, bert_test))
        stage1_models_for_gating["BERT_Baseline"] = (val_pred_b, test_pred_b, bert_test)
        summary["stage1"]["bert_baseline"] = {
            "global_threshold": th_b,
            "val_macro_f1": round(val_f1_b, 4),
            "per_task_thresholds": th_b_task,
            "test_overall": evaluate_sentence_metrics(y_test, test_pred_b, bert_test),
        }

    if has_deb:
        deb_val = np.load(deb_val_path).astype(float)
        deb_test = np.load(deb_test_path).astype(float)
        assert len(deb_val) == len(val_df), f"Lệch số dòng DeBERTa Val: {len(deb_val)} vs {len(val_df)}"
        assert len(deb_test) == len(test_df), f"Lệch số dòng DeBERTa Test: {len(deb_test)} vs {len(test_df)}"
        assert not np.isnan(deb_val).any() and not np.isnan(deb_test).any(), "Phát hiện NaN trong DeBERTa probs!"

        th_d, val_f1_d = tune_threshold(y_val, deb_val)
        th_d_task = tune_per_task_thresholds(val_df, y_val, deb_val)

        # (a) DeBERTa dùng ngưỡng toàn cục
        val_pred_d = (deb_val >= th_d).astype(int)
        test_pred_d = (deb_test >= th_d).astype(int)
        stage1_test_rows.extend(build_stage1_task_table("DeBERTa_BM25_GlobalTh", test_df, y_test, test_pred_d, deb_test))
        stage1_models_for_gating["DeBERTa_BM25"] = (val_pred_d, test_pred_d, deb_test)

        # (b) DeBERTa dùng ngưỡng riêng từng task_type
        test_pred_d_task = apply_per_task_predictions(test_df, deb_test, th_d_task, default_th=th_d)
        stage1_test_rows.extend(build_stage1_task_table("DeBERTa_BM25_TaskTh", test_df, y_test, test_pred_d_task, deb_test))

        summary["stage1"]["deberta_bm25"] = {
            "global_threshold": th_d,
            "val_macro_f1": round(val_f1_d, 4),
            "per_task_thresholds": th_d_task,
            "test_overall_global_th": evaluate_sentence_metrics(y_test, test_pred_d, deb_test),
            "test_overall_task_th": evaluate_sentence_metrics(y_test, test_pred_d_task, deb_test),
        }

    # (c) ENSEMBLE BERT + DeBERTa-v3-NLI
    best_stage1_name = None
    best_stage1_val_preds = None
    best_stage1_test_preds = None
    best_stage1_test_probs = None

    if has_bert and has_deb:
        alpha_g, th_g, val_f1_ens_g = tune_ensemble_global(y_val, bert_val, deb_val)
        ens_val_g = alpha_g * deb_val + (1.0 - alpha_g) * bert_val
        ens_test_g = alpha_g * deb_test + (1.0 - alpha_g) * bert_test
        val_pred_ens_g = (ens_val_g >= th_g).astype(int)
        test_pred_ens_g = (ens_test_g >= th_g).astype(int)

        stage1_test_rows.extend(
            build_stage1_task_table(
                f"Ensemble_Global(a={alpha_g:.2f})", test_df, y_test, test_pred_ens_g, ens_test_g
            )
        )
        stage1_models_for_gating["Ensemble_Global"] = (val_pred_ens_g, test_pred_ens_g, ens_test_g)

        # Task-aware Ensemble (mỗi tác vụ 1 cặp alpha & ngưỡng riêng trên Valid)
        task_ens_params = tune_ensemble_per_task(val_df, y_val, bert_val, deb_val)
        ens_val_t, val_pred_ens_t = apply_per_task_ensemble(
            val_df, bert_val, deb_val, task_ens_params, default_alpha=alpha_g, default_th=th_g
        )
        ens_test_t, test_pred_ens_t = apply_per_task_ensemble(
            test_df, bert_test, deb_test, task_ens_params, default_alpha=alpha_g, default_th=th_g
        )
        val_f1_ens_t = float(f1_score(y_val, val_pred_ens_t, average="macro", zero_division=0))

        stage1_test_rows.extend(
            build_stage1_task_table("Ensemble_TaskAware", test_df, y_test, test_pred_ens_t, ens_test_t)
        )
        stage1_models_for_gating["Ensemble_TaskAware"] = (val_pred_ens_t, test_pred_ens_t, ens_test_t)

        summary["stage1"]["ensemble_global"] = {
            "alpha_deberta": alpha_g,
            "threshold": th_g,
            "val_macro_f1": round(val_f1_ens_g, 4),
            "test_overall": evaluate_sentence_metrics(y_test, test_pred_ens_g, ens_test_g),
        }
        summary["stage1"]["ensemble_task_aware"] = {
            "per_task_params": task_ens_params,
            "val_macro_f1": round(val_f1_ens_t, 4),
            "test_overall": evaluate_sentence_metrics(y_test, test_pred_ens_t, ens_test_t),
        }

        # Chọn mô hình Giai đoạn 1 tốt nhất dựa trên Valid
        if val_f1_ens_t >= val_f1_ens_g:
            best_stage1_name = "Ensemble_TaskAware"
            best_stage1_val_preds, best_stage1_test_preds, best_stage1_test_probs = (
                val_pred_ens_t, test_pred_ens_t, ens_test_t
            )
        else:
            best_stage1_name = "Ensemble_Global"
            best_stage1_val_preds, best_stage1_test_preds, best_stage1_test_probs = (
                val_pred_ens_g, test_pred_ens_g, ens_test_g
            )
    elif has_deb:
        best_stage1_name = "DeBERTa_BM25"
        best_stage1_val_preds, best_stage1_test_preds, best_stage1_test_probs = stage1_models_for_gating["DeBERTa_BM25"]
    elif has_bert:
        best_stage1_name = "BERT_Baseline"
        best_stage1_val_preds, best_stage1_test_preds, best_stage1_test_probs = stage1_models_for_gating["BERT_Baseline"]

    if stage1_test_rows:
        df_s1 = pd.DataFrame(stage1_test_rows)
        df_s1.to_csv(os.path.join(out_dir, "stage1_ablation_test.csv"), index=False)
        print("\n" + "=" * 88)
        print("KẾT QUẢ GIAI ĐOẠN 1 TRÊN TẬP TEST (NGƯỠNG DÒ TRÊN VALID)")
        print("=" * 88)
        print(df_s1.to_string(index=False))

    # GIAI ĐOẠN 2: TOKEN-LEVEL SPAN DETECTION & END-TO-END 2-STAGE PIPELINE
    best_e2e_test_spans = None

    if has_tok and val_gold_spans is not None and test_gold_spans is not None:
        tok_val_recs = load_jsonl(tok_val_path)
        tok_test_recs = load_jsonl(tok_test_path)
        assert len(tok_val_recs) == len(val_df), f"Lệch số dòng Token Val: {len(tok_val_recs)} vs {len(val_df)}"
        assert len(tok_test_recs) == len(test_df), f"Lệch số dòng Token Test: {len(tok_test_recs)} vs {len(test_df)}"

        # Dò ngưỡng token cho chế độ Oracle (trên các câu ảo giác thật của Val)
        val_pos_idx = [i for i, gs in enumerate(val_gold_spans) if len(gs) > 0]
        test_pos_idx = [i for i, gs in enumerate(test_gold_spans) if len(gs) > 0]

        oracle_best_th, oracle_best_f1 = 0.50, -1.0
        for th in np.arange(0.20, 0.86, 0.05):
            preds_v = [probs_to_spans(tok_val_recs[i]["token_probs"], float(th), args.gap_bridge) for i in val_pos_idx]
            m = evaluate_span_metrics([val_gold_spans[i] for i in val_pos_idx], preds_v)
            if m["char_span_f1"] > oracle_best_f1:
                oracle_best_f1, oracle_best_th = m["char_span_f1"], round(float(th), 4)

        # Chấm Oracle trên Test (tách theo từng task_type)
        oracle_test_rows = []
        test_oracle_spans_all = [
            probs_to_spans(rec["token_probs"], oracle_best_th, args.gap_bridge) for rec in tok_test_recs
        ]
        for task in TASKS:
            t_idx = [i for i in test_pos_idx if test_df.loc[i, "task_type"] == task]
            if not t_idx:
                continue
            mt = evaluate_span_metrics([test_gold_spans[i] for i in t_idx], [test_oracle_spans_all[i] for i in t_idx])
            oracle_test_rows.append(
                {
                    "Mode": f"Oracle_Stage2(th={oracle_best_th:.2f})",
                    "Task": task,
                    "N_Hallu": len(t_idx),
                    "Char_Span_F1": round(mt["char_span_f1"], 4),
                    "Char_Prec": round(mt["char_prec"], 4),
                    "Char_Rec": round(mt["char_rec"], 4),
                    "Span_F1_IoU05": round(mt["span_f1_iou05"], 4),
                    "Mean_IoU_Hallu": round(mt["mean_iou_hallu"], 4),
                }
            )
        mt_oracle_all = evaluate_span_metrics(
            [test_gold_spans[i] for i in test_pos_idx], [test_oracle_spans_all[i] for i in test_pos_idx]
        )
        oracle_test_rows.append(
            {
                "Mode": f"Oracle_Stage2(th={oracle_best_th:.2f})",
                "Task": "OVERALL",
                "N_Hallu": len(test_pos_idx),
                "Char_Span_F1": round(mt_oracle_all["char_span_f1"], 4),
                "Char_Prec": round(mt_oracle_all["char_prec"], 4),
                "Char_Rec": round(mt_oracle_all["char_rec"], 4),
                "Span_F1_IoU05": round(mt_oracle_all["span_f1_iou05"], 4),
                "Mean_IoU_Hallu": round(mt_oracle_all["mean_iou_hallu"], 4),
            }
        )

        df_oracle = pd.DataFrame(oracle_test_rows)
        df_oracle.to_csv(os.path.join(out_dir, "stage2_oracle_test.csv"), index=False)
        summary["stage2"]["oracle"] = {
            "token_threshold": oracle_best_th,
            "test_overall": mt_oracle_all,
        }

        print("\n" + "=" * 88)
        print("ĐÁNH GIÁ ORACLE GIAI ĐOẠN 2 (TRÊN CÁC CÂU ẢO GIÁC THẬT CỦA TẬP TEST)")
        print("=" * 88)
        print(df_oracle.to_string(index=False))

        # Ghép End-to-End 2 giai đoạn (Gating bởi từng mô hình Giai đoạn 1 + Standalone)
        e2e_rows = []

        # Token Standalone (không dùng Giai đoạn 1, dự đoán span trên toàn bộ 18.589 câu)
        standalone_th, _ = tune_token_threshold_end2end(
            val_gold_spans, np.ones(len(val_df), dtype=int), tok_val_recs, args.gap_bridge
        )
        test_spans_standalone = [
            probs_to_spans(rec["token_probs"], standalone_th, args.gap_bridge) for rec in tok_test_recs
        ]
        # Suy ngược nhãn mức câu từ việc có ít nhất 1 span hay không
        test_preds_from_tok = np.array([1 if len(sp) > 0 else 0 for sp in test_spans_standalone], dtype=int)
        e2e_rows.extend(
            build_end2end_task_table(
                f"0_Token_Standalone(th={standalone_th:.2f})",
                test_df,
                y_test,
                test_preds_from_tok,
                test_gold_spans,
                test_spans_standalone,
            )
        )
        summary["stage2"]["token_standalone"] = {
            "token_threshold": standalone_th,
            "test_sentence": evaluate_sentence_metrics(y_test, test_preds_from_tok),
            "test_span": evaluate_span_metrics(test_gold_spans, test_spans_standalone),
        }

        # Các tổ hợp 2 giai đoạn: Stage 1 Gating -> Stage 2 Token Span
        for s1_name, (s1_val_p, s1_test_p, _) in stage1_models_for_gating.items():
            tok_th_e2e, val_e2e_m = tune_token_threshold_end2end(
                val_gold_spans, s1_val_p, tok_val_recs, args.gap_bridge
            )
            test_gated_spans = [
                probs_to_spans(rec["token_probs"], tok_th_e2e, args.gap_bridge) if s1 == 1 else []
                for s1, rec in zip(s1_test_p, tok_test_recs)
            ]
            label_name = f"2Stage_{s1_name}+Token(t={tok_th_e2e:.2f})"
            e2e_rows.extend(
                build_end2end_task_table(
                    label_name, test_df, y_test, s1_test_p, test_gold_spans, test_gated_spans
                )
            )
            summary["stage2"][f"two_stage_{s1_name}"] = {
                "token_threshold": tok_th_e2e,
                "val_char_span_f1": round(val_e2e_m["char_span_f1"], 4),
                "test_sentence": evaluate_sentence_metrics(y_test, s1_test_p),
                "test_span": evaluate_span_metrics(test_gold_spans, test_gated_spans),
            }
            if s1_name == best_stage1_name:
                best_e2e_test_spans = test_gated_spans

        df_e2e = pd.DataFrame(e2e_rows)
        df_e2e.to_csv(os.path.join(out_dir, "stage2_end2end_test.csv"), index=False)

        print("\n" + "=" * 88)
        print("BẢNG 4 CHỈ SỐ END-TO-END TRÊN TOÀN BỘ TẬP TEST")
        print("=" * 88)
        print(df_e2e.to_string(index=False))

    # Xuất mẫu phân tích lỗi
    if best_stage1_name is not None:
        err_samples = collect_error_samples(
            test_df,
            y_test,
            best_stage1_test_preds,
            best_stage1_test_probs,
            gold_spans=test_gold_spans,
            pred_spans=best_e2e_test_spans,
            max_per_group=15,
        )
        with open(os.path.join(out_dir, "error_analysis_samples.json"), "w", encoding="utf-8") as f:
            json.dump(
                {"selected_stage1_model": best_stage1_name, "samples": err_samples},
                f,
                indent=2,
                ensure_ascii=False,
            )

    with open(os.path.join(out_dir, "evaluation_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 88)
    print(f"SUCCESSFULL! Đã xuất bảng kết quả báo cáo tại: {out_dir}")
    for fname in [
        "stage1_ablation_test.csv",
        "stage2_oracle_test.csv",
        "stage2_end2end_test.csv",
        "evaluation_summary.json",
        "error_analysis_samples.json",
    ]:
        fpath = os.path.join(out_dir, fname)
        if os.path.exists(fpath):
            print(f"  - {fname}")
    print("=" * 88)


if __name__ == "__main__":
    main()
