from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score


def _to_logit(p: np.ndarray) -> np.ndarray:
    p_c = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p_c / (1.0 - p_c))


def _fit_platt(p: np.ndarray, y: np.ndarray) -> Tuple[float, float, np.ndarray]:
    x = _to_logit(p).reshape(-1, 1)
    clf = LogisticRegression(C=1e4, solver="lbfgs")
    clf.fit(x, y.astype(int))
    a = float(clf.coef_[0, 0])
    b = float(clf.intercept_[0])
    cal = clf.predict_proba(x)[:, 1]
    return round(a, 6), round(b, 6), cal


def _best_f1_threshold(p: np.ndarray, y: np.ndarray) -> float:
    best_th, best_f1 = 0.50, -1.0
    for th in np.arange(0.10, 0.91, 0.01):
        score = f1_score(y, (p >= th).astype(int), average="macro")
        if score > best_f1:
            best_f1, best_th = score, float(th)
    return round(best_th, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_jsonl", required=True)
    ap.add_argument("--deberta_val_probs", required=True)
    ap.add_argument("--bert_val_probs", default="")
    ap.add_argument("--eval_summary", default="")
    ap.add_argument("--out", default="models/calibration.json")
    args = ap.parse_args()

    val_df = pd.read_json(args.val_jsonl, lines=True)
    y_all = val_df["label"].values.astype(int)
    p_deb = np.load(args.deberta_val_probs)
    assert len(val_df) == len(p_deb), "Lệch số dòng giữa val_sent.jsonl và deberta_val_probs.npy!"

    p_bert: Optional[np.ndarray] = None
    if args.bert_val_probs and Path(args.bert_val_probs).exists():
        p_bert = np.load(args.bert_val_probs)
        assert len(val_df) == len(p_bert), "Lệch số dòng giữa val_sent.jsonl và bert_val_probs.npy!"

    alphas: Dict[str, float] = {"QA": 0.80, "Summary": 1.00, "Data2txt": 0.55}
    if args.eval_summary and Path(args.eval_summary).exists():
        summary = json.loads(Path(args.eval_summary).read_text(encoding="utf-8"))
        per_task = ((summary.get("stage1") or {}).get("ensemble_task_aware") or {}).get("per_task_params") or {}
        for t in ("QA", "Summary", "Data2txt"):
            if t in per_task and "alpha" in per_task[t]:
                alphas[t] = float(per_task[t]["alpha"])

    per_task_out: Dict[str, Dict[str, Dict[str, float]]] = {}
    cal_thresholds: Dict[str, Dict[str, float]] = {"deberta": {}, "ensemble": {}, "bert": {}}
    raw_ens_all = np.zeros_like(p_deb, dtype=np.float64)
    cal_ens_all = np.zeros_like(p_deb, dtype=np.float64)

    for task in ("QA", "Summary", "Data2txt"):
        mask = (val_df["task_type"] == task).values
        if not mask.any():
            continue
        y_t = y_all[mask]
        per_task_out[task] = {}

        a_d, b_d, cal_d = _fit_platt(p_deb[mask], y_t)
        per_task_out[task]["deberta"] = {"a": a_d, "b": b_d, "use_logit": True}
        cal_thresholds["deberta"][task] = _best_f1_threshold(cal_d, y_t)

        if p_bert is not None:
            a_b, b_b, cal_b = _fit_platt(p_bert[mask], y_t)
            per_task_out[task]["bert"] = {"a": a_b, "b": b_b, "use_logit": True}
            cal_thresholds["bert"][task] = _best_f1_threshold(cal_b, y_t)

            alpha = alphas.get(task, 0.75)
            p_e = alpha * p_deb[mask] + (1.0 - alpha) * p_bert[mask]
            raw_ens_all[mask] = p_e
            a_e, b_e, cal_e = _fit_platt(p_e, y_t)
            per_task_out[task]["ensemble"] = {"a": a_e, "b": b_e, "use_logit": True}
            cal_thresholds["ensemble"][task] = _best_f1_threshold(cal_e, y_t)
            cal_ens_all[mask] = cal_e

    payload = {
        "method": "per_task_platt_scaling",
        "per_task": per_task_out,
        "calibrated_thresholds": cal_thresholds,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Đã lưu cấu hình hiệu chỉnh tại: {out_path}")
    if p_bert is not None:
        print(
            f"Validation Ensemble PR-AUC: Raw = {average_precision_score(y_all, raw_ens_all):.4f} "
            f"-> Platt Calibrated = {average_precision_score(y_all, cal_ens_all):.4f}"
        )


if __name__ == "__main__":
    main()
