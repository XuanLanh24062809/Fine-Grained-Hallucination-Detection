"""
generate_confusion_chart.py — Script riêng chỉ để vẽ biểu đồ Confusion Matrix 2x2
so sánh Token Standalone (1-Stage) vs. 2-Stage Ensemble Task-Aware.

Lưu chung vào thư mục chứa 7 biểu đồ trên Google Colab:
  /content/drive/MyDrive/hallucination_project/outputs/report_charts/fig_confusion_matrix.png
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


STYLE_CONFIG: Dict[str, Any] = {
    "font_family": "Times New Roman",
    "font_size": 10.5,
    "title_size": 11.5,
    "suptitle_size": 13.0,
    "dpi": 300,
    "bg_color": "white",
    "axis_color": "#000000",
    "text_color": "#000000",
}

DEFAULT_EVAL_JSON = "/content/drive/MyDrive/hallucination_project/outputs/evaluation_reports/evaluation_summary.json"
DEFAULT_OUT_DIR = "/content/drive/MyDrive/hallucination_project/outputs/report_charts"


def apply_style() -> None:
    available_fonts = {f.name for f in font_manager.fontManager.ttflist}
    serif_candidates = [STYLE_CONFIG["font_family"], "Times New Roman", "DejaVu Serif", "Liberation Serif"]
    chosen_serif = next((fn for fn in serif_candidates if fn in available_fonts), "DejaVu Serif")

    plt.rcParams.update({
        "font.family": chosen_serif,
        "font.serif": [chosen_serif, "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": STYLE_CONFIG["font_size"],
        "text.color": "#000000",
        "axes.titlesize": STYLE_CONFIG["title_size"],
        "axes.titleweight": "bold",
        "axes.titlecolor": "#000000",
        "axes.labelsize": STYLE_CONFIG["font_size"],
        "axes.labelcolor": "#000000",
        "axes.edgecolor": STYLE_CONFIG["axis_color"],
        "axes.linewidth": 0.9,
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "figure.facecolor": STYLE_CONFIG["bg_color"],
        "axes.facecolor": STYLE_CONFIG["bg_color"],
        "savefig.facecolor": STYLE_CONFIG["bg_color"],
        "savefig.dpi": STYLE_CONFIG["dpi"],
    })


def resolve_eval_json(explicit_path: Optional[str]) -> Optional[Path]:
    if explicit_path:
        p = Path(explicit_path)
        if p.is_file():
            return p
        if p.is_dir() and (p / "evaluation_summary.json").exists():
            return p / "evaluation_summary.json"

    default_p = Path(DEFAULT_EVAL_JSON)
    if default_p.exists():
        return default_p

    for root in ("/content/drive/MyDrive/hallucination_project", "eval_full_results", "."):
        if os.path.exists(root):
            matches = glob.glob(os.path.join(root, "**", "evaluation_summary.json"), recursive=True)
            if matches:
                return Path(matches[0])
    return None


def compute_2x2_matrix(sent_stats: Dict[str, Any], total_samples: int = 18589) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """
    Trả về:
      - counts_2x2: [[TN, FP], [FN, TP]]
      - pct_2x2: chuẩn hóa theo từng hàng (tỷ lệ % trên tổng số câu Grounded thật và Hallucinated thật)
      - summary_dict: chứa tn, fp, fn, tp, total_true_neg, total_true_pos
    """
    n_true_pos = int(sent_stats["n_hallu_true"])
    n_pred_pos = int(sent_stats["n_hallu_pred"])
    recall = float(sent_stats["hallu_recall"])

    tp = int(round(recall * n_true_pos))
    fn = int(n_true_pos - tp)
    fp = int(max(0, n_pred_pos - tp))
    n_true_neg = int(max(0, total_samples - n_true_pos))
    tn = int(max(0, n_true_neg - fp))

    counts = np.array([[tn, fp], [fn, tp]], dtype=int)
    row_sums = counts.sum(axis=1, keepdims=True)
    pct = np.divide(counts * 100.0, np.maximum(1, row_sums))

    info = {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "total_true_neg": n_true_neg,
        "total_true_pos": n_true_pos,
    }
    return counts, pct, info


def draw_cm_panel(
    ax: plt.Axes,
    counts: np.ndarray,
    pct: np.ndarray,
    title: str,
    cmap_name: str = "Blues",
    vmax: float = 100.0,
) -> None:
    im = ax.imshow(pct, cmap=cmap_name, vmin=0.0, vmax=vmax, aspect="auto")

    class_labels = ["Grounded (0)", "Hallucinated (1)"]
    cell_roles = [["TN", "FP"], ["FN", "TP"]]

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(class_labels, fontweight="bold", fontsize=10, color="#000000")
    ax.set_yticklabels(class_labels, fontweight="bold", fontsize=10, color="#000000", rotation=90, va="center")
    ax.set_xlabel("Predicted Class", fontweight="bold", fontsize=10.5, labelpad=8, color="#000000")
    ax.set_ylabel("True Class", fontweight="bold", fontsize=10.5, labelpad=8, color="#000000")
    ax.set_title(title, pad=10, fontsize=STYLE_CONFIG["title_size"], fontweight="bold", color="#000000")

    ax.set_xticks([0.5], minor=True)
    ax.set_yticks([0.5], minor=True)
    ax.grid(which="minor", color="#000000", linestyle="-", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)

    for r in range(2):
        for c in range(2):
            c_val = int(counts[r, c])
            p_val = float(pct[r, c])
            role = cell_roles[r][c]
            txt_color = "#ffffff" if p_val >= 58.0 else "#000000"
            ax.text(
                c,
                r,
                f"{role}\n{c_val:,}\n({p_val:.2f}%)",
                ha="center",
                va="center",
                fontsize=9.5,
                fontweight="bold",
                color=txt_color,
            )

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8.5, colors="#000000")
    cbar.set_label("Row Share (%)", fontsize=9, color="#000000")


def plot_confusion_comparison(es_data: Dict[str, Any], out_dir: Path, stem: str, fmt: str, lang: str) -> Path:
    s2 = es_data["stage2"]
    m1_stats = s2["token_standalone"]["test_sentence"]
    m2_stats = s2["two_stage_Ensemble_TaskAware"]["test_sentence"]
    total_sents = 18589

    c1, p1, info1 = compute_2x2_matrix(m1_stats, total_sents)
    c2, p2, info2 = compute_2x2_matrix(m2_stats, total_sents)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9))
    title_1 = (
        "(a) Token Standalone (1-Stage, th=0.80)"
        if lang == "en"
        else "(a) Token Standalone (1-Stage, th=0.80)"
    )
    title_2 = (
        "(b) 2-Stage Ensemble Task-Aware"
        if lang == "en"
        else "(b) 2-Stage Ensemble Task-Aware"
    )
    suptitle = (
        f"Sentence-Level Confusion Matrix on Test Set"
        if lang == "en"
        else f"Ma trận nhầm lẫn mức câu trên tập Test"
    )

    draw_cm_panel(axes[0], c1, p1, title_1, cmap_name="Blues", vmax=100.0)
    draw_cm_panel(axes[1], c2, p2, title_2, cmap_name="Blues", vmax=100.0)

    fig.suptitle(suptitle, fontsize=STYLE_CONFIG["suptitle_size"], fontweight="bold", color="#000000", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{stem}.{fmt}"
    fig.savefig(out_path, dpi=STYLE_CONFIG["dpi"], bbox_inches="tight")
    plt.close(fig)

    print(f"Đã lưu biểu đồ Confusion Matrix: {out_path}")
    print(f"  - 1-Stage Token Standalone : TN={info1['tn']:,}, FP={info1['fp']:,}, FN={info1['fn']:,}, TP={info1['tp']:,}")
    print(f"  - 2-Stage Ensemble TaskAware: TN={info2['tn']:,}, FP={info2['fp']:,}, FN={info2['fn']:,}, TP={info2['tp']:,}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Tạo riêng biểu đồ Confusion Matrix 2x2 và lưu chung vào thư mục report_charts.")
    parser.add_argument("--eval_json", type=str, default=DEFAULT_EVAL_JSON, help="Đường dẫn tới evaluation_summary.json")
    parser.add_argument("--out_dir", type=str, default=DEFAULT_OUT_DIR, help="Thư mục lưu ảnh output (mặc định lưu chung với 7 fig trên Drive)")
    parser.add_argument("--stem", type=str, default="fig_confusion_matrix", help="Tên file xuất (không kèm đuôi)")
    parser.add_argument("--fmt", type=str, default="png", choices=["png", "svg", "pdf"], help="Định dạng file xuất")
    parser.add_argument("--dpi", type=int, default=300, help="Độ phân giải DPI")
    parser.add_argument("--lang", type=str, default="vi", choices=["vi", "en"], help="Ngôn ngữ nhãn biểu đồ")
    args = parser.parse_args()

    STYLE_CONFIG["dpi"] = args.dpi
    apply_style()

    eval_path = resolve_eval_json(args.eval_json)
    if eval_path is None or not eval_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy evaluation_summary.json (đã thử '{args.eval_json}'). "
        )

    es_data = json.loads(eval_path.read_text(encoding="utf-8"))
    plot_confusion_comparison(es_data, Path(args.out_dir), args.stem, args.fmt, args.lang)


if __name__ == "__main__":
    main()
