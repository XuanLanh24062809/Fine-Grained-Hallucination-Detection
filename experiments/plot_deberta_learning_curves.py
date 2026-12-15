import argparse
import glob
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def find_latest_trainer_state(model_dir: Path):
    direct = model_dir / "trainer_state.json"
    if direct.exists():
        return direct
    ckpts = glob.glob(str(model_dir / "checkpoint-*"))
    if not ckpts:
        return None
    ckpts = sorted(ckpts, key=lambda p: int(os.path.basename(p).split("-")[-1]))
    for ck in reversed(ckpts):
        st = Path(ck) / "trainer_state.json"
        if st.exists():
            return st
    return None


def plot_run(state_path: Path, title: str, out_png: Path, metric_keys):
    data = json.loads(state_path.read_text(encoding="utf-8"))
    hist = data.get("log_history", [])
    tr_rows = [x for x in hist if "loss" in x and "eval_loss" not in x]
    ev_rows = [x for x in hist if "eval_loss" in x]

    tr_df = pd.DataFrame(tr_rows)
    ev_df = pd.DataFrame(ev_rows)
    ev_df.to_csv(out_png.with_suffix(".csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    if not tr_df.empty:
        axes[0].plot(tr_df["step"], tr_df["loss"], alpha=0.85, color="#2563eb", lw=1.6, label="Training Loss")
    if not ev_df.empty:
        axes[0].plot(ev_df["step"], ev_df["eval_loss"], marker="s", color="#dc2626", lw=2.0, label="Validation Loss")
    axes[0].set_title("(a) Training Loss vs. Validation Loss", fontweight="bold")
    axes[0].set_xlabel("Training Steps")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle="--", alpha=0.45)
    axes[0].legend()

    colors = ["#1e3a8a", "#0d9488", "#f59e0b"]
    for idx, (k, lbl) in enumerate(metric_keys):
        if k in ev_df.columns:
            axes[1].plot(ev_df["step"], ev_df[k], marker="o", lw=2.0, color=colors[idx % len(colors)], label=lbl)
    axes[1].set_title("(b) Validation Metrics theo bước huấn luyện", fontweight="bold")
    axes[1].set_xlabel("Training Steps")
    axes[1].set_ylabel("Score")
    axes[1].grid(True, linestyle="--", alpha=0.45)
    axes[1].legend()

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_png} & {out_png.with_suffix('.csv')} (from {state_path})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project_dir", default="/content/drive/MyDrive/hallucination_project")
    args = ap.parse_args()
    out_root = Path(args.project_dir) / "outputs"
    save_dir = out_root / "report_learning_curves"
    save_dir.mkdir(parents=True, exist_ok=True)

    runs = [
        ("sent_deberta_nli_full", "Quá trình huấn luyện DeBERTa-v3-NLI Task-Aware",
         [("eval_macro_f1", "Val Macro-F1"), ("eval_hallu_f1", "Val Hallu-F1"), ("eval_hallu_recall", "Val Hallu-Recall")]),
        ("token_deberta_full", "Quá trình huấn luyện DeBERTa-v3 Token Classification",
         [("eval_token_f1", "Val Token-F1"), ("eval_token_precision", "Val Token-Precision"), ("eval_token_recall", "Val Token-Recall")]),
        ("sent_bert_full", "Quá trình huấn luyện BERT-base Baseline",
         [("eval_macro_f1", "Val Macro-F1"), ("eval_hallu_f1", "Val Hallu-F1"), ("eval_hallu_recall", "Val Hallu-Recall")]),
    ]
    for folder, title, mkeys in runs:
        st = find_latest_trainer_state(out_root / folder)
        if st:
            plot_run(st, title, save_dir / f"curve_{folder}.png", mkeys)
        else:
            print(f"Không tìm thấy trainer_state.json trong {out_root / folder}")
            return


if __name__ == "__main__":
    main()
