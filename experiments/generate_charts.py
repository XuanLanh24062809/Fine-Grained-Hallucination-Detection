"""
7 biểu đồ:
  1. fig1_stage1_ablation_by_task           : Ablation Giai đoạn 1 theo tác vụ (Macro-F1 & Hallu-F1)
  2. fig2_stage1_overall_and_generalization : 6 chỉ số Giai đoạn 1 & đối chiếu Validation vs. Test
  3. fig3_stage2_end2end_vs_oracle          : Giai đoạn 2 End-to-End vs. Standalone vs. Cận trên Oracle
  4. fig4_confusion_and_error_analysis      : So sánh TP/FP/FN & 45 mẫu phân tích lỗi
  5. fig5_bert_training_curve               : Đường cong huấn luyện BERT-base Baseline
  6. fig6_deberta_sentence_learning_curve   : Đường cong huấn luyện DeBERTa-v3-NLI Task-Aware
  7. fig7_deberta_token_learning_curve      : Đường cong huấn luyện DeBERTa-v3 Token Classification

"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# CẤU HÌNH GIAO DIỆN & MÀU SẮC
STYLE_CONFIG: Dict[str, Any] = {
    "font_family": "Times New Roman",
    "font_size": 10,
    "title_size": 11.5,
    "suptitle_size": 13.0,
    "dpi": 300,
    "bg_color": "white",
    "grid_color": "#cbd5e1",
    "axis_color": "#000000",
    "text_color": "#000000",
    "colors": {
        "bert": "#94a3b8",
        "deberta_global": "#60a5fa",
        "deberta_task": "#2563eb",
        "ens_global": "#0d9488",
        "ens_task": "#1e3a8a",
        "oracle": "#dc2626",
        "amber": "#f59e0b", 
        "emerald": "#059669",
        "val_bar": "#93c5fd",
        "test_bar": "#1e3a8a",
        "qa": "#2563eb",
        "summary": "#0d9488",
        "data2txt": "#f59e0b",
    },
}

DEFAULT_BERT_TRAINING_LOG: List[Dict[str, float]] = [
    {"step": 2000,  "loss": 0.458911, "eval_loss": 0.457848, "eval_macro_f1": 0.678110, "eval_hallu_recall": 0.395419, "eval_hallu_f1": 0.417834},
    {"step": 4000,  "loss": 0.406837, "eval_loss": 0.411240, "eval_macro_f1": 0.703239, "eval_hallu_recall": 0.458107, "eval_hallu_f1": 0.465544},
    {"step": 6000,  "loss": 0.382323, "eval_loss": 0.408865, "eval_macro_f1": 0.721443, "eval_hallu_recall": 0.500904, "eval_hallu_f1": 0.499399},
    {"step": 8000,  "loss": 0.357606, "eval_loss": 0.559139, "eval_macro_f1": 0.718719, "eval_hallu_recall": 0.398433, "eval_hallu_f1": 0.484249},
    {"step": 10000, "loss": 0.379114, "eval_loss": 0.387246, "eval_macro_f1": 0.726806, "eval_hallu_recall": 0.462327, "eval_hallu_f1": 0.504274},
    {"step": 12000, "loss": 0.284757, "eval_loss": 0.571461, "eval_macro_f1": 0.725430, "eval_hallu_recall": 0.449066, "eval_hallu_f1": 0.500672},
    {"step": 14000, "loss": 0.332545, "eval_loss": 0.571230, "eval_macro_f1": 0.724194, "eval_hallu_recall": 0.468957, "eval_hallu_f1": 0.500644},
    {"step": 16000, "loss": 0.309931, "eval_loss": 0.557699, "eval_macro_f1": 0.728677, "eval_hallu_recall": 0.465943, "eval_hallu_f1": 0.507718},
    {"step": 17544, "loss": 0.305110, "eval_loss": 0.578599, "eval_macro_f1": 0.729183, "eval_hallu_recall": 0.478602, "eval_hallu_f1": 0.509791},
]


def apply_matplotlib_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": [STYLE_CONFIG["font_family"], "Times New Roman", "Times", "DejaVu Serif"],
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
        "legend.frameon": True,
        "legend.facecolor": STYLE_CONFIG["bg_color"],
        "legend.edgecolor": STYLE_CONFIG["grid_color"],
        "legend.labelcolor": "#000000",
    })


def _style_axis(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.grid(axis=grid_axis, linestyle="--", alpha=0.45, color=STYLE_CONFIG["grid_color"])
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str, fmt: str) -> Path:
    out_path = out_dir / f"{stem}.{fmt}"
    fig.savefig(out_path, dpi=STYLE_CONFIG["dpi"], bbox_inches="tight")
    plt.close(fig)
    print(f" Đã lưu: {out_path}")
    return out_path


def _t(lang: str, vi: str, en: str) -> str:
    return en if lang == "en" else vi

def find_trainer_state(explicit_path: str, outputs_dir: Optional[Path], candidate_subdirs: Sequence[str]) -> Optional[Path]:
    if explicit_path:
        p = Path(explicit_path)
        if p.is_file():
            return p
        if p.is_dir():
            direct = p / "trainer_state.json"
            if direct.exists():
                return direct

    if outputs_dir is None or not outputs_dir.exists():
        return None

    search_roots: List[Path] = []
    for sub in candidate_subdirs:
        d = outputs_dir / sub
        if d.exists():
            search_roots.append(d)
            if (d / "best_model").exists():
                search_roots.append(d / "best_model")

    for root in search_roots:
        direct = root / "trainer_state.json"
        if direct.exists():
            return direct
        ckpts = glob.glob(str(root / "checkpoint-*"))
        if ckpts:
            ckpts_sorted = sorted(
                ckpts,
                key=lambda x: int(os.path.basename(x).split("-")[-1]) if os.path.basename(x).split("-")[-1].isdigit() else -1,
            )
            for ck in reversed(ckpts_sorted):
                st = Path(ck) / "trainer_state.json"
                if st.exists():
                    return st
    return None


def parse_training_history(
    state_path: Optional[Path] = None,
    csv_path: Optional[Path] = None,
    fallback_rows: Optional[List[Dict[str, float]]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[str]]:

    if state_path is not None and state_path.exists():
        data = json.loads(state_path.read_text(encoding="utf-8"))
        hist = data.get("log_history", [])
        tr_rows = [r for r in hist if "loss" in r and "eval_loss" not in r and "step" in r]
        ev_rows = [r for r in hist if "eval_loss" in r and "step" in r]
        tr_df = pd.DataFrame(tr_rows).sort_values("step") if tr_rows else pd.DataFrame()
        ev_df = pd.DataFrame(ev_rows).sort_values("step") if ev_rows else pd.DataFrame()
        return tr_df, ev_df, str(state_path)

    if csv_path is not None and csv_path.exists():
        df = pd.read_csv(csv_path)
        col_map = {c.lower().strip(): c for c in df.columns}
        step_col = col_map.get("step")
        if step_col is None:
            raise ValueError(f"File CSV {csv_path} thiếu cột 'step' / 'Step'.")
        df = df.rename(columns={step_col: "step"})

        rename_dict = {}
        for c in df.columns:
            cl = c.lower().strip().replace(" ", "_")
            if cl in ("training_loss", "train_loss"):
                rename_dict[c] = "loss"
            elif cl in ("validation_loss", "val_loss"):
                rename_dict[c] = "eval_loss"
            elif cl in ("macro_f1", "val_macro_f1"):
                rename_dict[c] = "eval_macro_f1"
            elif cl in ("hallu_f1", "val_hallu_f1"):
                rename_dict[c] = "eval_hallu_f1"
            elif cl in ("hallu_recall", "val_hallu_recall"):
                rename_dict[c] = "eval_hallu_recall"
            elif cl in ("token_f1", "val_token_f1"):
                rename_dict[c] = "eval_token_f1"
            elif cl in ("token_precision", "val_token_precision"):
                rename_dict[c] = "eval_token_precision"
            elif cl in ("token_recall", "val_token_recall"):
                rename_dict[c] = "eval_token_recall"
        df = df.rename(columns=rename_dict).sort_values("step")

        tr_df = df[["step", "loss"]].dropna() if "loss" in df.columns else pd.DataFrame()
        ev_df = df.dropna(subset=["eval_loss"]) if "eval_loss" in df.columns else df
        return tr_df, ev_df, str(csv_path)

    if fallback_rows:
        df = pd.DataFrame(fallback_rows).sort_values("step")
        tr_df = df[["step", "loss"]].dropna()
        ev_df = df.dropna(subset=["eval_loss"])
        return tr_df, ev_df, "embedded_notebook_log"

    return pd.DataFrame(), pd.DataFrame(), None


def smooth_series(values: np.ndarray, window: int = 5) -> np.ndarray:
    if len(values) < max(15, window * 2):
        return values
    s = pd.Series(values)
    return s.rolling(window=window, min_periods=1, center=True).mean().to_numpy()


def plot_fig1_stage1_ablation(s1: pd.DataFrame, out_dir: Path, fmt: str, lang: str, split_panels: bool) -> None:
    C = STYLE_CONFIG["colors"]
    tasks = ["QA", "Summary", "Data2txt", "OVERALL"]
    model_order = [
        ("1_BERT_Baseline", "BERT Baseline", C["bert"]),
        ("DeBERTa_BM25_GlobalTh", "DeBERTa+BM25 (GlobalTh)", C["deberta_global"]),
        ("DeBERTa_BM25_TaskTh", "DeBERTa+BM25 (TaskTh)", C["deberta_task"]),
        ("Ensemble_Global(a=0.75)", "Ensemble (Global)", C["ens_global"]),
        ("Ensemble_TaskAware", "Ensemble (Task-Aware)", C["ens_task"]),
    ]

    def draw_panel(ax: plt.Axes, metric: str, title: str, ylim: Tuple[float, float], jump_text: str, jump_xy: Tuple[float, float], jump_xytext: Tuple[float, float]) -> None:
        x = np.arange(len(tasks))
        width = 0.155
        for i, (m_key, m_lbl, color) in enumerate(model_order):
            sub = s1[s1["Model"] == m_key].set_index("Task")
            vals = [float(sub.loc[t, metric]) for t in tasks]
            bars = ax.bar(x + (i - 2) * width, vals, width, label=m_lbl, color=color, edgecolor="white", linewidth=0.5)
            if i in (0, 4):
                for b, v in zip(bars, vals):
                    ax.text(
                        b.get_x() + b.get_width() / 2,
                        v + 0.011,
                        f"{v:.3f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.8,
                        fontweight="bold" if i == 4 else "normal",
                        color=STYLE_CONFIG["text_color"] if i == 4 else "#000000",
                    )
        ax.set_xticks(x)
        ax.set_xticklabels(tasks, fontweight="bold")
        ax.set_ylim(*ylim)
        ax.set_ylabel(metric.replace("_", "-"))
        ax.set_title(title, pad=10)
        _style_axis(ax, "y")

    s_bert = s1[(s1["Model"] == "1_BERT_Baseline") & (s1["Task"] == "Summary")].iloc[0]
    s_best = s1[(s1["Model"] == "Ensemble_TaskAware") & (s1["Task"] == "Summary")].iloc[0]
    d_macro = (s_best["Macro_F1"] - s_bert["Macro_F1"]) * 100
    d_hallu = (s_best["Hallu_F1"] - s_bert["Hallu_F1"]) * 100
    ratio_hallu = s_best["Hallu_F1"] / max(1e-9, s_bert["Hallu_F1"])

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    draw_panel(
        axes[0], "Macro_F1",
        _t(lang, "(a) Binary Macro-F1 theo tác vụ", "(a) Binary Macro-F1 by Task"),
        (0.45, 0.92), f"+{d_macro:.2f}pp", (1 + 2 * 0.155, s_best["Macro_F1"]), (0.82, 0.825),
    )
    draw_panel(
        axes[1], "Hallu_F1",
        _t(lang, "(b) Hallucination-Class F1 theo tác vụ", "(b) Hallucination-Class F1 by Task"),
        (0.08, 0.80), f"+{d_hallu:.2f}pp ({ratio_hallu:.1f}x)", (1 + 2 * 0.155, s_best["Hallu_F1"]), (0.92, 0.60),
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.02), fontsize=8.8)
    fig.suptitle(
        _t(lang,
           "So sánh Ablation trên tập Test (N = 18.589 câu, 1.484 ảo giác thật)",
           "Ablation Study on Test Set (N = 18,589 sentences, 1,484 hallucinations)"),
        fontsize=STYLE_CONFIG["suptitle_size"], fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0.06, 1, 0.94])
    _save_fig(fig, out_dir, "fig1_stage1_ablation_by_task", fmt)

    if split_panels:
        for suffix, metric, ttl, ylim, jtxt, jxy, jxyt in [
            ("fig1a_stage1_macro_f1", "Macro_F1", _t(lang, "Stage 1: Binary Macro-F1 theo tác vụ (Test Set)", "Stage 1: Binary Macro-F1 by Task (Test Set)"), (0.45, 0.92), f"+{d_macro:.2f}pp", (1 + 2 * 0.155, s_best["Macro_F1"]), (0.82, 0.825)),
            ("fig1b_stage1_hallu_f1", "Hallu_F1", _t(lang, "Stage 1: Hallucination-Class F1 theo tác vụ (Test Set)", "Stage 1: Hallucination-Class F1 by Task (Test Set)"), (0.08, 0.80), f"+{d_hallu:.2f}pp ({ratio_hallu:.1f}x)", (1 + 2 * 0.155, s_best["Hallu_F1"]), (0.92, 0.60)),
        ]:
            f_sub, ax_sub = plt.subplots(figsize=(7.6, 4.9))
            draw_panel(ax_sub, metric, ttl, ylim, jtxt, jxy, jxyt)
            ax_sub.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8.2)
            plt.tight_layout()
            _save_fig(f_sub, out_dir, suffix, fmt)


# FIG 2 — STAGE 1 OVERALL & VAL VS TEST GENERALIZATION
def plot_fig2_stage1_overall(es: Dict[str, Any], out_dir: Path, fmt: str, lang: str, split_panels: bool) -> None:
    C = STYLE_CONFIG["colors"]
    s1_ov = es["stage1"]
    ov_models = [
        ("BERT Baseline", s1_ov["bert_baseline"]["test_overall"], C["bert"]),
        ("DeBERTa (GlobalTh)", s1_ov["deberta_bm25"]["test_overall_global_th"], C["deberta_global"]),
        ("DeBERTa (TaskTh)", s1_ov["deberta_bm25"]["test_overall_task_th"], C["deberta_task"]),
        ("Ensemble (Global)", s1_ov["ensemble_global"]["test_overall"], C["ens_global"]),
        ("Ensemble (Task-Aware)", s1_ov["ensemble_task_aware"]["test_overall"], C["ens_task"]),
    ]
    metrics_keys = [
        ("macro_f1", "Macro-F1"),
        ("hallu_f1", "Hallu-F1"),
        ("hallu_recall", "Recall"),
        ("hallu_prec", "Precision"),
        ("pr_auc", "PR-AUC"),
        ("roc_auc", "ROC-AUC"),
    ]
    gen_items = [
        ("BERT\nBaseline", s1_ov["bert_baseline"]["val_macro_f1"], s1_ov["bert_baseline"]["test_overall"]["macro_f1"]),
        ("DeBERTa\n(GlobalTh)", s1_ov["deberta_bm25"]["val_macro_f1"], s1_ov["deberta_bm25"]["test_overall_global_th"]["macro_f1"]),
        ("Ensemble\n(Global)", s1_ov["ensemble_global"]["val_macro_f1"], s1_ov["ensemble_global"]["test_overall"]["macro_f1"]),
        ("Ensemble\n(Task-Aware)", s1_ov["ensemble_task_aware"]["val_macro_f1"], s1_ov["ensemble_task_aware"]["test_overall"]["macro_f1"]),
    ]

    def draw_a(ax: plt.Axes) -> None:
        xm = np.arange(len(metrics_keys))
        w2 = 0.155
        for i, (lbl, d, col) in enumerate(ov_models):
            vals = [float(d[k]) for k, _ in metrics_keys]
            bars = ax.bar(xm + (i - 2) * w2, vals, w2, label=lbl, color=col, edgecolor="white", linewidth=0.5)
            for j, (b, v) in enumerate(zip(bars, vals)):
                if (i == 0) or (i == 4 and j <= 3) or (i == 2 and j >= 4):
                    ax.text(
                        b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}",
                        ha="center", va="bottom", fontsize=7.5,
                        fontweight="bold" if i != 0 else "normal",
                        color=STYLE_CONFIG["text_color"] if i != 0 else "#000000",
                    )
        ax.set_xticks(xm)
        ax.set_xticklabels([lbl for _, lbl in metrics_keys], fontweight="bold")
        ax.set_ylim(0.35, 0.99)
        ax.set_ylabel(_t(lang, "Giá trị", "Score"))
        ax.set_title(_t(lang, "(a) Tổng hợp 6 metric Stage 1", "(a) Stage 1 Six-Metric Overview"), pad=10)
        _style_axis(ax, "y")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=8.2)

    def draw_b(ax: plt.Axes) -> None:
        xg = np.arange(len(gen_items))
        wg = 0.32
        val_scores = [x[1] for x in gen_items]
        test_scores = [x[2] for x in gen_items]
        ax.bar(xg - wg / 2, val_scores, wg, label=_t(lang, "Validation (16.404 câu)", "Validation (16,404 sents)"), color=C["val_bar"], edgecolor="#1d4ed8", linewidth=0.7)
        ax.bar(xg + wg / 2, test_scores, wg, label=_t(lang, "Test (18.589 câu)", "Test (18,589 sents)"), color=C["test_bar"], edgecolor="#0f172a", linewidth=0.7)
        for idx, (v_s, t_s) in enumerate(zip(val_scores, test_scores)):
            ax.text(idx - wg / 2, v_s + 0.004, f"{v_s:.4f}", ha="center", va="bottom", fontsize=7.5, color="#000000")
            ax.text(idx + wg / 2, t_s + 0.004, f"{t_s:.4f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#000000")
        ax.set_xticks(xg)
        ax.set_xticklabels([x[0] for x in gen_items], fontweight="bold", fontsize=8.8)
        ax.set_ylim(0.70, 0.82)
        ax.set_ylabel("Binary Macro-F1")
        ax.set_title(_t(lang, "(b) Khả năng tổng quát hóa: Validation và Test", "(b) Generalization: Validation vs Test"), pad=10)
        _style_axis(ax, "y")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8.4)

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.5), gridspec_kw={"width_ratios": [1.35, 1.0]})
    draw_a(axes[0])
    draw_b(axes[1])
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    _save_fig(fig, out_dir, "fig2_stage1_overall_and_generalization", fmt)

    if split_panels:
        fa, axa = plt.subplots(figsize=(8.0, 4.9))
        draw_a(axa); plt.tight_layout()
        _save_fig(fa, out_dir, "fig2a_stage1_six_metrics", fmt)
        fb, axb = plt.subplots(figsize=(6.8, 4.9))
        draw_b(axb); plt.tight_layout()
        _save_fig(fb, out_dir, "fig2b_val_vs_test_generalization", fmt)


# 5. FIG 3 — STAGE 2 END-TO-END VS STANDALONE VS ORACLE
def plot_fig3_stage2_e2e(s2_e2e: pd.DataFrame, s2_ora: pd.DataFrame, out_dir: Path, fmt: str, lang: str, split_panels: bool) -> None:
    C = STYLE_CONFIG["colors"]
    pipe_order = [
        ("0_Token_Standalone(th=0.80)", "Token\nStandalone\n(1-Stage)"),
        ("2Stage_BERT_Baseline+Token(t=0.40)", "2-Stage\nBERT\n+Token"),
        ("2Stage_DeBERTa_BM25+Token(t=0.45)", "2-Stage\nDeBERTa\n+Token"),
        ("2Stage_Ensemble_Global+Token(t=0.50)", "2-Stage\nEns. Global\n+Token"),
        ("2Stage_Ensemble_TaskAware+Token(t=0.50)", "2-Stage\nEns. TaskAware\n+Token"),
    ]
    ov_e2e = s2_e2e[s2_e2e["Task"] == "OVERALL"].set_index("Pipeline")
    ora_ov = s2_ora[s2_ora["Task"] == "OVERALL"].iloc[0]

    def draw_a(ax: plt.Axes) -> None:
        xp = np.arange(len(pipe_order))
        wp = 0.25
        b_f1 = [float(ov_e2e.loc[k, "Binary_Macro_F1"]) for k, _ in pipe_order]
        c_f1 = [float(ov_e2e.loc[k, "Char_Span_F1"]) for k, _ in pipe_order]
        s_f1 = [float(ov_e2e.loc[k, "Span_F1_IoU05"]) for k, _ in pipe_order]

        bars_b = ax.bar(xp - wp, b_f1, wp, label="Binary Macro-F1 (Stage 1)", color="#cbd5e1", edgecolor="#475569", linewidth=0.6)
        bars_c = ax.bar(xp, c_f1, wp, label="Char-level Span F1 (End-to-End)", color=C["deberta_task"], edgecolor="white")
        bars_s = ax.bar(xp + wp, s_f1, wp, label="Span F1 @ IoU05 (End-to-End)", color="#0f766e", edgecolor="white")

        for bars in (bars_b, bars_c, bars_s):
            for b in bars:
                v = b.get_height()
                off = 0.015 if abs(v - float(ora_ov["Char_Span_F1"])) > 0.025 else 0.024
                ax.text(b.get_x() + b.get_width() / 2, v + off, f"{v:.3f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#000000")

        ax.axhline(ora_ov["Char_Span_F1"], color=C["oracle"], linestyle="--", linewidth=1.4, label=f"Oracle Char-F1 ({ora_ov['Char_Span_F1']:.4f})")
        ax.axhline(ora_ov["Span_F1_IoU05"], color="#d97706", linestyle=":", linewidth=1.5, label=f"Oracle Span-F1@0.5 ({ora_ov['Span_F1_IoU05']:.4f})")

        ax.set_xticks(xp)
        ax.set_xticklabels([lbl for _, lbl in pipe_order], fontsize=8.3, fontweight="bold")
        ax.set_ylim(0.25, 0.87)
        ax.set_ylabel("F1 Score")
        ax.set_title(_t(lang, "(a) Hiệu năng End-to-End tập Test và Cận trên Oracle", "(a) Overall End-to-End Performance vs Oracle Upper Bound"), pad=10)
        _style_axis(ax, "y")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8.0)

    def draw_b(ax: plt.Axes) -> None:
        t_list = ["QA", "Summary", "Data2txt", "OVERALL"]
        ora_by_t = s2_ora.set_index("Task")
        series_b = [
            ("Token Standalone (th=0.80)", [float(s2_e2e[(s2_e2e["Pipeline"] == "0_Token_Standalone(th=0.80)") & (s2_e2e["Task"] == t)]["Char_Span_F1"].iloc[0]) for t in t_list], C["bert"]),
            ("2-Stage BERT+Token", [float(s2_e2e[(s2_e2e["Pipeline"] == "2Stage_BERT_Baseline+Token(t=0.40)") & (s2_e2e["Task"] == t)]["Char_Span_F1"].iloc[0]) for t in t_list], C["amber"]),
            ("2-Stage DeBERTa+Token", [float(s2_e2e[(s2_e2e["Pipeline"] == "2Stage_DeBERTa_BM25+Token(t=0.45)") & (s2_e2e["Task"] == t)]["Char_Span_F1"].iloc[0]) for t in t_list], C["deberta_global"]),
            ("2-Stage Ens. TaskAware+Token", [float(s2_e2e[(s2_e2e["Pipeline"] == "2Stage_Ensemble_TaskAware+Token(t=0.50)") & (s2_e2e["Task"] == t)]["Char_Span_F1"].iloc[0]) for t in t_list], C["ens_task"]),
            ("Oracle Stage 2", [float(ora_by_t.loc[t, "Char_Span_F1"]) for t in t_list], C["oracle"]),
        ]
        xt = np.arange(len(t_list))
        wt = 0.155
        for i, (lbl, vals, col) in enumerate(series_b):
            bars = ax.bar(xt + (i - 2) * wt, vals, wt, label=lbl, color=col, alpha=0.90 if i == 4 else 1.0, edgecolor="white", linewidth=0.5)
            if i in (0, 3, 4):
                for b, v in zip(bars, vals):
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold" if i >= 3 else "normal", color="#000000")
        ax.set_xticks(xt)
        ax.set_xticklabels(t_list, fontweight="bold")
        ax.set_ylim(0.05, 0.96)
        ax.set_ylabel("Char-level Span F1")
        ax.set_title(_t(lang, "(b) Char-level Span F1 theo từng tác vụ (End-to-End và Oracle)", "(b) Char-level Span F1 by Task (End-to-End vs Oracle)"), pad=10)
        _style_axis(ax, "y")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8.0)

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.9), gridspec_kw={"width_ratios": [1.12, 1.25]})
    draw_a(axes[0])
    draw_b(axes[1])
    fig.suptitle(
        _t(lang,
           "Giai đoạn 2 — Đánh giá khả năng khoanh vùng Ảo giác (Oracle & End-to-End trên 18.589 câu Test)",
           "Stage 2 — Fine-Grained Span Localization (Oracle & End-to-End on 18,589 Test Sentences)"),
        fontsize=STYLE_CONFIG["suptitle_size"], fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0.08, 1, 0.94])
    _save_fig(fig, out_dir, "fig3_stage2_end2end_vs_oracle", fmt)

    if split_panels:
        fa, axa = plt.subplots(figsize=(7.6, 5.2))
        draw_a(axa); plt.tight_layout()
        _save_fig(fa, out_dir, "fig3a_stage2_overall_vs_oracle", fmt)
        fb, axb = plt.subplots(figsize=(7.8, 5.2))
        draw_b(axb); plt.tight_layout()
        _save_fig(fb, out_dir, "fig3b_stage2_per_task_char_f1", fmt)


# 6. FIG 4 — TP / FP / FN COMPARISON & ERROR ANALYSIS BREAKDOWN
def plot_fig4_confusion_and_errors(es: Dict[str, Any], ea: Dict[str, Any], out_dir: Path, fmt: str, lang: str, split_panels: bool) -> None:
    C = STYLE_CONFIG["colors"]
    s2_es = es["stage2"]
    cm_models = [
        ("Token Standalone\n(1-Stage, th=0.80)", s2_es["token_standalone"]["test_sentence"]),
        ("BERT Baseline\n(2-Stage)", s2_es["two_stage_BERT_Baseline"]["test_sentence"]),
        ("DeBERTa+BM25\n(2-Stage GlobalTh)", s2_es["two_stage_DeBERTa_BM25"]["test_sentence"]),
        ("Ensemble Global\n(2-Stage)", s2_es["two_stage_Ensemble_Global"]["test_sentence"]),
        ("Ensemble TaskAware\n(2-Stage)", s2_es["two_stage_Ensemble_TaskAware"]["test_sentence"]),
    ]
    n_true = int(cm_models[0][1]["n_hallu_true"])
    tps, fps, fns = [], [], []
    for _, d in cm_models:
        tp = round(float(d["hallu_recall"]) * n_true)
        fp = int(d["n_hallu_pred"]) - tp
        fn = n_true - tp
        tps.append(tp); fps.append(fp); fns.append(fn)

    fp_drop_pct = (fps[0] - fps[-1]) / max(1, fps[0]) * 100

    def draw_a(ax: plt.Axes) -> None:
        xc = np.arange(len(cm_models))
        wc = 0.25
        b_tp = ax.bar(xc - wc, tps, wc, label=_t(lang, "True Positive", "True Positive"), color=C["ens_global"])
        b_fp = ax.bar(xc, fps, wc, label=_t(lang, "False Positive", "False Positive"), color=C["oracle"])
        b_fn = ax.bar(xc + wc, fns, wc, label=_t(lang, "False Negative", "False Negative"), color=C["amber"])
        for bars in (b_tp, b_fp, b_fn):
            for b in bars:
                v = int(b.get_height())
                ax.text(b.get_x() + b.get_width() / 2, v + 22, f"{v}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#000000")
        ax.set_xticks(xc)
        ax.set_xticklabels([x[0] for x in cm_models], fontsize=8.2, fontweight="bold")
        ax.set_ylim(0, 1750)
        ax.set_ylabel(_t(lang, f"Số lượng câu", f"Sentence Count"))
        ax.set_title(_t(lang, "(a) So sánh TP / FP / FN giữa các chiến lược trên Test Set", "(a) TP / FP / FN Outcome Comparison (Test Set)"), pad=10)
        _style_axis(ax, "y")
        ax.legend(loc="upper right", fontsize=8)

    def draw_b(ax: plt.Axes) -> None:
        err_groups = ["Top 15 FP\n(p ≥ 0.985)", "Top 15 FN\n(p ≤ 0.002)", "Top 15 Low-IoU\n(Char IoU = 0.0)"]
        ea_s = ea["samples"]
        counts_task = {t: [] for t in ["QA", "Summary", "Data2txt"]}
        for grp_key in ["FP", "FN", "low_iou_spans"]:
            vc = pd.Series([x["task_type"] for x in ea_s[grp_key]]).value_counts()
            for t in ["QA", "Summary", "Data2txt"]:
                counts_task[t].append(int(vc.get(t, 0)))

        xe = np.arange(len(err_groups))
        bottom = np.zeros(3)
        colors_t = {"QA": C["qa"], "Summary": C["summary"], "Data2txt": C["data2txt"]}
        for t in ["QA", "Summary", "Data2txt"]:
            vals = np.array(counts_task[t])
            ax.bar(xe, vals, 0.52, bottom=bottom, label=t, color=colors_t[t], edgecolor="white", linewidth=0.8)
            for idx, v in enumerate(vals):
                if v > 0:
                    ax.text(idx, bottom[idx] + v / 2, f"{t}\n({v})", ha="center", va="center", fontsize=8.5, fontweight="bold", color="white")
            bottom += vals
        ax.set_xticks(xe)
        ax.set_xticklabels(err_groups, fontsize=8.8, fontweight="bold")
        ax.set_ylim(0, 18.5)
        ax.set_ylabel(_t(lang, "Số mẫu lỗi cực đoan", "Extreme Error Samples"))
        ax.set_title(_t(lang, "(b) Phân bố 45 mẫu phân tích lỗi theo tác vụ", "(b) Task Breakdown of 45 Extreme Error Samples"), pad=10)
        _style_axis(ax, "y")
        ax.legend(loc="upper right", ncol=3, fontsize=8.3)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.25, 1.0]})
    draw_a(axes[0])
    draw_b(axes[1])
    plt.tight_layout()
    _save_fig(fig, out_dir, "fig4_confusion_and_error_analysis", fmt)

    if split_panels:
        fa, axa = plt.subplots(figsize=(7.8, 4.8))
        draw_a(axa); plt.tight_layout()
        _save_fig(fa, out_dir, "fig4a_tp_fp_fn_reduction", fmt)
        fb, axb = plt.subplots(figsize=(6.4, 4.8))
        draw_b(axb); plt.tight_layout()
        _save_fig(fb, out_dir, "fig4b_error_analysis_breakdown", fmt)


# 7. HÀM CHUNG VẼ ĐƯỜNG CONG HUẤN LUYỆN (BERT, DEBERTA SENTENCE, DEBERTA TOKEN)
def _annotate_line_series(
    ax: plt.Axes,
    series_pairs: List[Tuple[np.ndarray, np.ndarray, str]],
    y_span: float,
) -> None:
    """Gắn giá trị số tại điểm đầu, điểm cực trị (min cho Loss, max cho Metric) và điểm cuối trên mọi đường line."""
    valid_x = [s for s, v, _ in series_pairs if len(s) > 0 and len(v) > 0]
    if not valid_x:
        return
    x_min = min(float(np.nanmin(s)) for s in valid_x)
    x_max = max(float(np.nanmax(s)) for s in valid_x)
    x_span = max(1.0, x_max - x_min)

    raw_items = []
    for steps_arr, vals_arr, ext_mode in series_pairs:
        if len(steps_arr) == 0 or len(vals_arr) == 0 or np.all(np.isnan(vals_arr)):
            continue
        ext_idx = int(np.nanargmin(vals_arr)) if ext_mode == "min" else int(np.nanargmax(vals_arr))
        ann_indices = sorted(set([0, ext_idx, len(vals_arr) - 1]))
        for ai in ann_indices:
            if np.isnan(vals_arr[ai]):
                continue
            x_val = float(steps_arr[ai])
            y_val = float(vals_arr[ai])
            x_norm = (x_val - x_min) / x_span
            raw_items.append((round(x_norm / 0.12), -y_val, ai, len(vals_arr), x_val, y_val, x_norm, ext_mode, ext_idx))

    raw_items.sort()
    placed_boxes: List[Tuple[float, float]] = []

    for _, _, ai, n_pts, x_val, y_val, x_norm, ext_mode, ext_idx in raw_items:
        base_dy = 0.036 * y_span
        if ext_mode == "min" and ai == ext_idx and ai not in (0, n_pts - 1):
            candidate_dys = [-base_dy * 1.25, base_dy, -base_dy * 2.15, base_dy * 1.95]
        else:
            candidate_dys = [
                base_dy,
                -base_dy * 1.25,
                base_dy * 1.95,
                -base_dy * 2.15,
                base_dy * 2.85,
                -base_dy * 3.05,
            ]

        chosen_dy = candidate_dys[0]
        for dy in candidate_dys:
            cand_yn = (y_val + dy) / y_span
            conflict = any(
                abs(x_norm - px) < 0.12 and abs(cand_yn - py) < 0.06
                for px, py in placed_boxes
            )
            if not conflict:
                chosen_dy = dy
                break

        placed_boxes.append((x_norm, (y_val + chosen_dy) / y_span))
        ha_align = "left" if ai == 0 else ("right" if ai == n_pts - 1 else "center")
        va_align = "bottom" if chosen_dy >= 0 else "top"
        ax.text(
            x_val,
            y_val + chosen_dy,
            f"{y_val:.4f}",
            ha=ha_align,
            va=va_align,
            fontsize=7.6,
            fontweight="bold",
            color="#000000",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85),
            zorder=5,
        )

def plot_learning_curve_generic(
    tr_df: pd.DataFrame,
    ev_df: pd.DataFrame,
    suptitle: str,
    loss_ylabel: str,
    metric_specs: List[Tuple[Sequence[str], str, str, str]],
    out_dir: Path,
    stem: str,
    fmt: str,
    lang: str,
    split_panels: bool,
    export_csv_name: Optional[str] = None,
    highlight_overfit_note: bool = False,
) -> None:
    C = STYLE_CONFIG["colors"]

    if ev_df.empty and tr_df.empty:
        return

    if export_csv_name and not ev_df.empty:
        csv_out = out_dir / export_csv_name
        ev_df.to_csv(csv_out, index=False)
        print(f"Đã xuất log CSV: {csv_out}")

    best_loss_step, best_loss_val = None, None
    if not ev_df.empty and "eval_loss" in ev_df.columns:
        best_idx = ev_df["eval_loss"].astype(float).idxmin()
        best_loss_step = float(ev_df.loc[best_idx, "step"])
        best_loss_val = float(ev_df.loc[best_idx, "eval_loss"])

    matched_metrics: List[Tuple[str, str, str, str]] = []
    if not ev_df.empty:
        ev_cols_lower = {c.lower(): c for c in ev_df.columns}
        for cands, lbl, col, ls in metric_specs:
            for cand in cands:
                if cand in ev_df.columns:
                    matched_metrics.append((cand, lbl, col, ls))
                    break
                if cand.lower() in ev_cols_lower:
                    matched_metrics.append((ev_cols_lower[cand.lower()], lbl, col, ls))
                    break
        if not matched_metrics:
            skip_sub = ("loss", "runtime", "per_second", "steps_per", "grad_norm", "learning_rate")
            auto_colors = [C["ens_task"], C["ens_global"], C["amber"], C["deberta_task"]]
            idx_c = 0
            for c in ev_df.columns:
                if c.startswith("eval_") and not any(sk in c.lower() for sk in skip_sub):
                    if pd.api.types.is_numeric_dtype(ev_df[c]):
                        pretty = c.replace("eval_", "Val ").replace("_", " ").title()
                        matched_metrics.append((c, pretty, auto_colors[idx_c % len(auto_colors)], "-" if idx_c < 2 else "--"))
                        idx_c += 1
                        if idx_c >= 4:
                            break

    def draw_loss_panel(ax: plt.Axes) -> None:
        all_loss_vals: List[float] = []
        loss_series_for_labels: List[Tuple[np.ndarray, np.ndarray, str]] = []
        if not tr_df.empty and "loss" in tr_df.columns:
            steps_tr = tr_df["step"].to_numpy(dtype=float)
            loss_tr = tr_df["loss"].to_numpy(dtype=float)
            all_loss_vals.extend(loss_tr.tolist())
            ax.plot(steps_tr, loss_tr, marker="o", color=C["deberta_task"], linewidth=2.0, label="Training Loss")
            loss_series_for_labels.append((steps_tr, loss_tr, "min"))

        if not ev_df.empty and "eval_loss" in ev_df.columns:
            steps_ev = ev_df["step"].to_numpy(dtype=float)
            loss_ev = ev_df["eval_loss"].to_numpy(dtype=float)
            all_loss_vals.extend(loss_ev.tolist())
            ax.plot(steps_ev, loss_ev, marker="s", color=C["oracle"], linewidth=2.0, label="Validation Loss")
            loss_series_for_labels.append((steps_ev, loss_ev, "min"))

        if all_loss_vals:
            y_min_all, y_max_all = float(np.nanmin(all_loss_vals)), float(np.nanmax(all_loss_vals))
            y_span = max(0.05, y_max_all - y_min_all)
            ax.set_ylim(max(0.0, y_min_all - 0.16 * y_span), y_max_all + 0.20 * y_span)
            _annotate_line_series(ax, loss_series_for_labels, y_span)

        ax.set_xlabel(_t(lang, "Training Steps", "Training Steps"))
        ax.set_ylabel(loss_ylabel)
        ax.set_title(_t(lang, "(a) Training Loss Curve & Validation Loss Curve", "(a) Training Loss vs Validation Loss"), pad=10)
        _style_axis(ax, "both")
        ax.legend(loc="upper right", fontsize=8.5)

    def draw_metrics_panel(ax: plt.Axes) -> None:
        if not ev_df.empty and matched_metrics:
            steps_ev = ev_df["step"].to_numpy(dtype=float)
            markers = ["o", "s", "^", "D"]
            all_vals: List[float] = []
            metric_series_for_labels: List[Tuple[np.ndarray, np.ndarray, str]] = []
            for idx, (col_name, lbl, col_hex, ls) in enumerate(matched_metrics):
                vals = ev_df[col_name].to_numpy(dtype=float)
                all_vals.extend(vals.tolist())
                metric_series_for_labels.append((steps_ev, vals, "max"))
                ax.plot(steps_ev, vals, marker=markers[idx % len(markers)], linewidth=2.0 if idx < 2 else 1.8, linestyle=ls, color=col_hex, label=lbl)
 
            if all_vals:
                ymin, ymax = float(np.nanmin(all_vals)), float(np.nanmax(all_vals))
                span = max(0.06, ymax - ymin)
                ax.set_ylim(max(0.0, ymin - 0.18 * span), min(1.02, ymax + 0.20 * span))
                _annotate_line_series(ax, metric_series_for_labels, span)
        else:
            ax.text(0.5, 0.5, "No validation metric columns found", ha="center", va="center", transform=ax.transAxes)

        ax.set_xlabel(_t(lang, "Training Steps", "Training Steps"))
        ax.set_ylabel(_t(lang, "Validation Score", "Validation Score"))
        ax.set_title(_t(lang, "(b) Validation Metrics over Training Steps", "(b) Validation Metrics over Training Steps"), pad=10)
        _style_axis(ax, "both")
        if matched_metrics:
            ax.legend(loc="lower right", fontsize=8.4)

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.9))
    draw_loss_panel(axes[0])
    draw_metrics_panel(axes[1])
    fig.suptitle(suptitle, fontsize=STYLE_CONFIG["suptitle_size"] - 0.4, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    _save_fig(fig, out_dir, stem, fmt)

    if split_panels:
        fa, axa = plt.subplots(figsize=(7.2, 4.6))
        draw_loss_panel(axa); plt.tight_layout()
        _save_fig(fa, out_dir, f"{stem}_a_loss", fmt)
        fb, axb = plt.subplots(figsize=(7.2, 4.6))
        draw_metrics_panel(axb); plt.tight_layout()
        _save_fig(fb, out_dir, f"{stem}_b_metrics", fmt)


# 8. MAIN ENTRYPOINT
def main() -> None:
    parser = argparse.ArgumentParser(description="Xuất toàn bộ biểu đồ báo cáo và đường cong huấn luyện.")
    parser.add_argument("--eval_dir", type=str, default="eval_full_results", help="Thư mục chứa stage1_ablation_test.csv, stage2_*.csv, evaluation_summary.json, error_analysis_samples.json")
    parser.add_argument("--outputs_dir", type=str, default="models", help="Thư mục chứa các checkpoint / trainer_state.json")
    parser.add_argument("--out_dir", type=str, default="charts_out", help="Thư mục lưu ảnh biểu đồ output")
    parser.add_argument("--fmt", type=str, default="png", choices=["png", "svg", "pdf"], help="Định dạng file xuất (png / svg / pdf)")
    parser.add_argument("--dpi", type=int, default=300, help="Độ phân giải DPI cho ảnh PNG")
    parser.add_argument("--lang", type=str, default="vi", choices=["vi", "en"], help="Ngôn ngữ tiêu đề biểu đồ")
    parser.add_argument("--split_panels", action="store_true", help="Xuất thêm từng khung hình đơn lẻ")

    parser.add_argument("--bert_state", type=str, default="", help="Đường dẫn trực tiếp trainer_state.json của BERT Baseline")
    parser.add_argument("--bert_csv", type=str, default="", help="Đường dẫn CSV log huấn luyện BERT")
    parser.add_argument("--deberta_sent_state", type=str, default="", help="Đường dẫn trực tiếp trainer_state.json của DeBERTa-v3-NLI Sentence")
    parser.add_argument("--deberta_sent_csv", type=str, default="", help="Đường dẫn CSV log huấn luyện DeBERTa Sentence")
    parser.add_argument("--deberta_token_state", type=str, default="", help="Đường dẫn trực tiếp trainer_state.json của DeBERTa-v3 Token Classification")
    parser.add_argument("--deberta_token_csv", type=str, default="", help="Đường dẫn CSV log huấn luyện DeBERTa Token")
    args = parser.parse_args()

    STYLE_CONFIG["dpi"] = args.dpi
    apply_matplotlib_style()

    eval_dir = Path(args.eval_dir)
    outputs_dir = Path(args.outputs_dir) if args.outputs_dir else None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    C = STYLE_CONFIG["colors"]

    print(f"BẮT ĐẦU XUẤT BIỂU ĐỒ (lang={args.lang}, fmt={args.fmt}, dpi={args.dpi}, out_dir={out_dir})")

    # FIG 1..4: Từ bộ kết quả evaluate.py
    s1_path = eval_dir / "stage1_ablation_test.csv"
    s2_ora_path = eval_dir / "stage2_oracle_test.csv"
    s2_e2e_path = eval_dir / "stage2_end2end_test.csv"
    es_path = eval_dir / "evaluation_summary.json"
    ea_path = eval_dir / "error_analysis_samples.json"

    if s1_path.exists():
        plot_fig1_stage1_ablation(pd.read_csv(s1_path), out_dir, args.fmt, args.lang, args.split_panels)
    else:
        print(f"  [Bỏ qua Fig 1] Không tìm thấy: {s1_path}")

    es_data = json.loads(es_path.read_text(encoding="utf-8")) if es_path.exists() else None
    if es_data is not None:
        plot_fig2_stage1_overall(es_data, out_dir, args.fmt, args.lang, args.split_panels)
    else:
        print(f"  [Bỏ qua Fig 2] Không tìm thấy: {es_path}")

    if s2_e2e_path.exists() and s2_ora_path.exists():
        plot_fig3_stage2_e2e(pd.read_csv(s2_e2e_path), pd.read_csv(s2_ora_path), out_dir, args.fmt, args.lang, args.split_panels)
    else:
        print(f"  [Bỏ qua Fig 3] Không tìm thấy: {s2_e2e_path} hoặc {s2_ora_path}")

    if es_data is not None and ea_path.exists():
        ea_data = json.loads(ea_path.read_text(encoding="utf-8"))
        plot_fig4_confusion_and_errors(es_data, ea_data, out_dir, args.fmt, args.lang, args.split_panels)
    else:
        print(f"  [Bỏ qua Fig 4] Không tìm thấy: {es_path} hoặc {ea_path}")

    # FIG 5: Đường cong huấn luyện BERT-base Baseline
    bert_st = find_trainer_state(args.bert_state, outputs_dir, ["sent_bert_full", "bert_baseline", "bert"])
    tr_b, ev_b, src_b = parse_training_history(
        state_path=bert_st,
        csv_path=Path(args.bert_csv) if args.bert_csv else None,
        fallback_rows=DEFAULT_BERT_TRAINING_LOG,
    )
    print(f"Nguồn log BERT Baseline: {src_b}")
    plot_learning_curve_generic(
        tr_b, ev_b,
        suptitle=_t(args.lang,
                    "Quá trình huấn luyện BERT-base Baseline",
                    "BERT-base Baseline Training Curve"),
        loss_ylabel="Weighted Cross-Entropy Loss",
        metric_specs=[
            (["eval_macro_f1", "eval_f1"], "Val Macro-F1", C["ens_task"], "-"),
            (["eval_hallu_f1"], "Val Hallu-F1", C["ens_global"], "-"),
            (["eval_hallu_recall", "eval_recall"], "Val Hallu-Recall", C["amber"], "--"),
        ],
        out_dir=out_dir,
        stem="fig5_bert_training_curve",
        fmt=args.fmt,
        lang=args.lang,
        split_panels=args.split_panels,
        export_csv_name="bert_baseline_training_log.csv",
        highlight_overfit_note=True,
    )

    # FIG 6: Đường cong huấn luyện DeBERTa-v3-NLI Task-Aware
    deb_s_st = find_trainer_state(
        args.deberta_sent_state,
        outputs_dir,
        ["sent_deberta_nli_full", "deberta_sentence", "sent_deberta", "stage1_deberta"],
    )
    tr_ds, ev_ds, src_ds = parse_training_history(
        state_path=deb_s_st,
        csv_path=Path(args.deberta_sent_csv) if args.deberta_sent_csv else None,
        fallback_rows=None,
    )
    if src_ds:
        print(f" Nguồn log DeBERTa Sentence: {src_ds}")
        plot_learning_curve_generic(
            tr_ds, ev_ds,
            suptitle=_t(args.lang,
                        "Quá trình huấn luyện DeBERTa-v3-NLI Task-Aware",
                        "DeBERTa-v3-NLI Task-Aware Learning Curve"),
            loss_ylabel="Task-Aware Weighted Loss",
            metric_specs=[
                (["eval_macro_f1", "eval_f1"], "Val Macro-F1", C["ens_task"], "-"),
                (["eval_hallu_f1"], "Val Hallu-F1", C["ens_global"], "-"),
                (["eval_hallu_recall", "eval_recall"], "Val Hallu-Recall", C["amber"], "--"),
                (["eval_hallu_prec", "eval_precision"], "Val Hallu-Precision", C["deberta_global"], ":"),
            ],
            out_dir=out_dir,
            stem="fig6_deberta_sentence_learning_curve",
            fmt=args.fmt,
            lang=args.lang,
            split_panels=args.split_panels,
            export_csv_name="deberta_sentence_training_log.csv",
            highlight_overfit_note=True,
        )
    else:
        print(
            " [Bỏ qua Fig 6 — DeBERTa Sentence] Chưa tìm thấy trainer_state.json hoặc CSV.\n"
        )

    # FIG 7: Đường cong huấn luyện DeBERTa-v3 Token Classification
    deb_t_st = find_trainer_state(
        args.deberta_token_state,
        outputs_dir,
        ["token_deberta_full", "deberta_token", "token_deberta", "stage2_token"],
    )
    tr_dt, ev_dt, src_dt = parse_training_history(
        state_path=deb_t_st,
        csv_path=Path(args.deberta_token_csv) if args.deberta_token_csv else None,
        fallback_rows=None,
    )
    if src_dt:
        print(f"Nguồn log DeBERTa Token: {src_dt}")
        plot_learning_curve_generic(
            tr_dt, ev_dt,
            suptitle=_t(args.lang,
                        "Quá trình huấn luyện DeBERTa-v3 Token Classification",
                        "DeBERTa-v3 Token Classification Learning Curve"),
            loss_ylabel="Token Cross-Entropy Loss",
            metric_specs=[
                (["eval_token_f1", "eval_char_span_f1", "eval_span_f1", "eval_f1"], "Val Token-F1", C["ens_task"], "-"),
                (["eval_token_precision", "eval_char_prec", "eval_precision"], "Val Token-Precision", C["ens_global"], "-"),
                (["eval_token_recall", "eval_char_rec", "eval_recall"], "Val Token-Recall", C["amber"], "--"),
                (["eval_mean_iou", "eval_mean_iou_hallu", "eval_iou"], "Val Mean IoU", C["deberta_global"], ":"),
            ],
            out_dir=out_dir,
            stem="fig7_deberta_token_learning_curve",
            fmt=args.fmt,
            lang=args.lang,
            split_panels=args.split_panels,
            export_csv_name="deberta_token_training_log.csv",
            highlight_overfit_note=True,
        )
    else:
        print(
            "  [Bỏ qua Fig 7 — DeBERTa Token] Chưa tìm thấy trainer_state.json hoặc CSV.\n"
        )

    print("HOÀN TẤT")


if __name__ == "__main__":
    main()
