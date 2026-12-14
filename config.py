import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = Path(os.getenv("VERITY_MODELS_DIR", str(ROOT_DIR / "models")))
TEMP_JOBS_DIR = Path(os.getenv("VERITY_TEMP_DIR", str(ROOT_DIR / "temp_jobs")))
STATIC_DIR = ROOT_DIR / "static"
TEMP_JOBS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH_CANDIDATES: Dict[str, List[Path]] = {
    "deberta_sentence": [
        Path(os.getenv("DEBERTA_SENT_DIR", "__NONE__")),
        MODELS_DIR / "deberta_sentence",
        MODELS_DIR / "sent_deberta_nli_full" / "best_model",
        ROOT_DIR / "outputs" / "sent_deberta_nli_full" / "best_model",
    ],
    "bert": [
        Path(os.getenv("BERT_BASE_DIR", "__NONE__")),
        MODELS_DIR / "bert_baseline",
        MODELS_DIR / "sent_bert_full" / "best_model",
        ROOT_DIR / "outputs" / "sent_bert_full" / "best_model",
    ],
    "deberta_token": [
        Path(os.getenv("DEBERTA_TOKEN_DIR", "__NONE__")),
        MODELS_DIR / "deberta_token",
        MODELS_DIR / "token_deberta_full" / "best_model",
        ROOT_DIR / "outputs" / "token_deberta_full" / "best_model",
    ],
}

USE_TASK_PREFIX: bool = os.getenv("USE_TASK_PREFIX", "true").lower() != "false"
MAX_LEN: int = int(os.getenv("VERITY_MAX_LEN", "512"))
BATCH_SIZE: int = int(os.getenv("VERITY_BATCH_SIZE", "16"))
TOKEN_INPUT_ORDER: str = os.getenv("TOKEN_INPUT_ORDER", "context_first")

DEFAULT_MODE: str = os.getenv("VERITY_DEFAULT_MODE", "deberta")

ENABLE_MARKDOWN_CLEAN: bool = os.getenv("VERITY_MARKDOWN_CLEAN", "true").lower() != "false"
ENABLE_BM25_QUERY_EXPANSION: bool = os.getenv("VERITY_BM25_EXPANSION", "true").lower() != "false"
ENABLE_SOFT_GATING: bool = os.getenv("VERITY_SOFT_GATING", "true").lower() != "false"
SOFT_GATE_TOKEN_THRESHOLD: float = float(os.getenv("VERITY_SOFT_GATE_TOKEN_TH", "0.90"))
SOFT_GATE_MAX_FLOOR: float = float(os.getenv("VERITY_SOFT_GATE_MAX_FLOOR", "0.15"))
SOFT_GATE_RATIO: float = float(os.getenv("VERITY_SOFT_GATE_RATIO", "0.45"))

DEFAULT_MODE_THRESHOLDS: Dict[str, Dict[str, Dict[str, float]]] = {
    "deberta": {
        "QA": {"alpha": 1.00, "sent_threshold": 0.10, "token_threshold": 0.45},
        "Summary": {"alpha": 1.00, "sent_threshold": 0.10, "token_threshold": 0.45},
        "Data2txt": {"alpha": 1.00, "sent_threshold": 0.41, "token_threshold": 0.45},
    },
    "ensemble": {
        "QA": {"alpha": 0.80, "sent_threshold": 0.12, "token_threshold": 0.50},
        "Summary": {"alpha": 1.00, "sent_threshold": 0.10, "token_threshold": 0.50},
        "Data2txt": {"alpha": 0.55, "sent_threshold": 0.52, "token_threshold": 0.50},
    },
    "bert": {
        "QA": {"alpha": 0.00, "sent_threshold": 0.17, "token_threshold": 0.40},
        "Summary": {"alpha": 0.00, "sent_threshold": 0.15, "token_threshold": 0.40},
        "Data2txt": {"alpha": 0.00, "sent_threshold": 0.61, "token_threshold": 0.40},
    },
}

DEFAULT_THRESHOLDS: Dict[str, Dict[str, float]] = {
    k: dict(v) for k, v in DEFAULT_MODE_THRESHOLDS[DEFAULT_MODE].items()
}

MAX_PDF_PAGES: int = int(os.getenv("MAX_PDF_PAGES", "40"))
MAX_PDF_SENTENCES: int = int(os.getenv("MAX_PDF_SENTENCES", "400"))
GAP_BRIDGE_CHARS: int = 2
MIN_TOKEN_PROB_RETURN: float = 0.15

# 4 bộ ví dụ mẫu nạp sẵn cho Tab 1 (phủ đủ 3 tác vụ + 1 ca sạch)
DEFAULT_PRESETS: List[Dict[str, str]] = [
    {
        "id": "preset_grounded",
        "label": "01 · Grounded (Sạch)",
        "task_type": "QA",
        "context": (
            "passage 1: The Central Public Library operates Monday through Friday from 8:00 a.m. to 6:00 p.m. "
            "On Saturdays, the library opens at 9:00 a.m. and closes at 4:00 p.m. It is closed on Sundays.\n\n"
            "passage 2: Visitors with a valid city library card can borrow up to 10 books at a time for a period of three weeks."
        ),
        "response": (
            "The Central Public Library is open from 8:00 a.m. to 6:00 p.m. on weekdays, and from 9:00 a.m. to 4:00 p.m. on Saturdays. "
            "Cardholders may borrow up to 10 books for three weeks."
        ),
    },
    {
        "id": "preset_data2txt",
        "label": "02 · Data2txt (Sai số liệu)",
        "task_type": "Data2txt",
        "context": (
            "name: Apna Indian Kitchen | address: 718 State St | city: Santa Barbara | state: CA | "
            "categories: Gluten-Free, Gastropubs, Vegan, Restaurants, Indian | business_stars: 4.5 | "
            "hours: Tuesday 16:30-21:00, Wednesday 16:30-21:00, Thursday 16:30-21:00, Friday 16:30-21:00, Saturday 16:30-21:00, Sunday 16:30-21:00 | "
            "attributes: OutdoorSeating: True, WiFi: free, Parking: street paid | "
            "review_info: Reviewers praise the garlic naan and vegan curry, though several note that it is closed on Mondays and parking can be tight."
        ),
        "response": (
            "Apna Indian Kitchen is a 5-star restaurant located on State Street in Santa Barbara. "
            "It offers vegan and gluten-free Indian dishes and stays open 24/7 with free private valet parking. "
            "Customers frequently recommend the garlic naan."
        ),
    },
    {
        "id": "preset_summary",
        "label": "03 · Summary (Suy diễn / Baseless)",
        "task_type": "Summary",
        "context": (
            "GreenGrid Energy today announced financial results for the third quarter ended September 30, 2026. "
            "Quarterly revenue reached $420 million, up 15% year-over-year, fueled by utility-scale battery storage projects in Texas and California.\n\n"
            "As part of its domestic capacity plan, GreenGrid Energy will invest $65 million to construct a new assembly facility in Nevada. "
            "Construction begins in April, with commercial operations targeted for late 2027. The site is expected to employ approximately 450 workers once operational.\n\n"
            "When asked about automotive partners, CEO Laura Chen stated that GreenGrid is in early exploratory discussions with several EV companies, "
            "though no long-term exclusive agreements have been finalized to date."
        ),
        "response": (
            "In Q3 2026, GreenGrid Energy reported revenue of $420 million, a 15% increase over the prior year. "
            "The company will invest $90 million to open a new Nevada factory in early 2027 that will employ 1,200 workers. "
            "Construction begins in April. GreenGrid also signed an exclusive 10-year supply deal with Tesla Energy."
        ),
    },
    {
        "id": "preset_qa",
        "label": "04 · QA (Ngoài ngữ cảnh)",
        "task_type": "QA",
        "context": (
            "Question: How many water samples did the coastal team collect and when?\n"
            "passage 1: Between June 4 and June 18, the coastal monitoring team collected 200 water samples across twelve estuary sites to measure salinity and dissolved oxygen.\n\n"
            "passage 2: All samples were analyzed at the regional marine laboratory using standard optical sensors. The public summary does not list the funding organization."
        ),
        "response": (
            "The coastal monitoring team collected 200 water samples across twelve estuary sites in June. "
            "The samples were analyzed at the regional marine laboratory. "
            "The research project was fully funded by NASA and the European Space Agency."
        ),
    },
]


def resolve_model_dir(model_key: str) -> Optional[Path]:
    for cand in MODEL_PATH_CANDIDATES.get(model_key, []):
        if str(cand) != "__NONE__" and cand.exists() and (cand / "config.json").exists():
            return cand
    return None


def _extract_stage2_token_threshold(data: Dict[str, Any]) -> Optional[float]:
    stage2 = data.get("stage2") or {}
    for key in ("best_token_threshold", "token_threshold", "oracle_best_threshold"):
        if isinstance(stage2, dict) and stage2.get(key) is not None:
            return round(float(stage2[key]), 2)
    for key in ("best_token_threshold", "token_threshold"):
        if data.get(key) is not None:
            return round(float(data[key]), 2)
    return None


def load_tuned_mode_defaults() -> Dict[str, Dict[str, Dict[str, float]]]:
    """Đọc đúng cấu trúc evaluation_summary.json (stage1 + stage2) cho cả 3 chế độ."""
    mode_defaults: Dict[str, Dict[str, Dict[str, float]]] = {
        mode_name: {task: dict(vals) for task, vals in tasks.items()}
        for mode_name, tasks in DEFAULT_MODE_THRESHOLDS.items()
    }

    summary_candidates = [
        ROOT_DIR / "evaluation_summary.json",
        MODELS_DIR / "evaluation_summary.json",
        ROOT_DIR / "outputs" / "evaluation_summary.json",
        ROOT_DIR / "outputs" / "evaluation_reports" / "evaluation_summary.json",
    ]

    loaded_summary = False
    for path in summary_candidates:
        if not path.exists():
            continue
        try:
            data: Dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
            stage1 = data.get("stage1") or {}
            tok_th = _extract_stage2_token_threshold(data)

            # 1) DeBERTa Task-Aware + BM25
            deb_block = stage1.get("deberta_bm25") or {}
            deb_per_task = deb_block.get("per_task_thresholds") or {}
            for task_name in ("QA", "Summary", "Data2txt"):
                if task_name in deb_per_task:
                    val_th = deb_per_task[task_name]
                    th_num = val_th.get("threshold") if isinstance(val_th, dict) else val_th
                    if th_num is not None:
                        mode_defaults["deberta"][task_name]["sent_threshold"] = round(float(th_num), 2)

            # 2) Ensemble Task-Aware
            ens_block = stage1.get("ensemble_task_aware") or {}
            ens_per_task = (
                ens_block.get("per_task_params")
                or data.get("task_aware_ensemble")
                or data.get("per_task_ensemble")
                or {}
            )
            for task_name in ("QA", "Summary", "Data2txt"):
                if task_name in ens_per_task and isinstance(ens_per_task[task_name], dict):
                    info = ens_per_task[task_name]
                    if info.get("alpha") is not None:
                        mode_defaults["ensemble"][task_name]["alpha"] = round(float(info["alpha"]), 2)
                    th_num = info.get("sent_threshold", info.get("threshold"))
                    if th_num is not None:
                        mode_defaults["ensemble"][task_name]["sent_threshold"] = round(float(th_num), 2)

            # 3) BERT Baseline
            bert_block = stage1.get("bert_baseline") or {}
            bert_per_task = bert_block.get("per_task_thresholds") or {}
            for task_name in ("QA", "Summary", "Data2txt"):
                if task_name in bert_per_task:
                    val_th = bert_per_task[task_name]
                    th_num = val_th.get("threshold") if isinstance(val_th, dict) else val_th
                    if th_num is not None:
                        mode_defaults["bert"][task_name]["sent_threshold"] = round(float(th_num), 2)

            if tok_th is not None:
                for m in mode_defaults.values():
                    for t in m.values():
                        t["token_threshold"] = tok_th

            loaded_summary = True
            break
        except Exception:
            pass

    if not loaded_summary:
        deb_dir = resolve_model_dir("deberta_sentence")
        if deb_dir and (deb_dir / "threshold.json").exists():
            try:
                th_data = json.loads((deb_dir / "threshold.json").read_text(encoding="utf-8"))
                per_task = th_data.get("per_task_thresholds", {})
                for task_name in ("QA", "Summary", "Data2txt"):
                    if task_name in per_task and "threshold" in per_task[task_name]:
                        mode_defaults["deberta"][task_name]["sent_threshold"] = round(
                            float(per_task[task_name]["threshold"]), 2
                        )
            except Exception:
                pass

    return mode_defaults


def load_tuned_defaults() -> Dict[str, Dict[str, float]]:
    mode_defaults = load_tuned_mode_defaults()
    return {k: dict(v) for k, v in mode_defaults.get(DEFAULT_MODE, mode_defaults["deberta"]).items()}


def load_calibration_params() -> Optional[Dict[str, Any]]:
    """Tự động nạp calibration.json (Platt Scaling theo tác vụ) nếu có."""
    candidates = [
        Path(os.getenv("VERITY_CALIBRATION_PATH", "__NONE__")),
        ROOT_DIR / "calibration.json",
        MODELS_DIR / "calibration.json",
        ROOT_DIR / "outputs" / "calibration.json",
    ]
    for path in candidates:
        if str(path) != "__NONE__" and path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("per_task"):
                    data["_path"] = str(path)
                    return data
            except Exception:
                pass
    return None
