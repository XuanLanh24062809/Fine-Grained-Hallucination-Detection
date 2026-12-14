from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

import config
from pdf_service import annotate_pdf_highlights, prepare_pdf_inputs
from pipeline import HallucinationPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("verity.app")

pipeline = HallucinationPipeline()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("Khởi động trên thiết bị: %s", pipeline.device)
    pipeline.load_models()
    logger.info("Trạng thái mô hình: %s", pipeline.available_models)
    yield
    logger.info("Đã tắt server Verity.")


app = FastAPI(
    title="Verity — Hallucination Audit API",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TextAnalyzeRequest(BaseModel):
    task_type: Literal["QA", "Summary", "Data2txt"] = "Summary"
    mode: Literal["ensemble", "deberta", "bert"] = "deberta"
    alpha: float = Field(1.00, ge=0.0, le=1.0)
    sent_threshold: float = Field(0.10, ge=0.0, le=1.0)
    token_threshold: float = Field(0.45, ge=0.0, le=1.0)
    query_expansion: bool = config.ENABLE_BM25_QUERY_EXPANSION
    soft_gating: bool = config.ENABLE_SOFT_GATING
    use_calibration: bool = False
    context: str
    response: str


@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    index_path = config.STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy static/index.html")
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.get("/api/config")
async def get_config():
    cal = pipeline.calibration_params
    return {
        "device": "cuda" if pipeline.device.type == "cuda" else "cpu",
        "available_models": pipeline.available_models,
        "model_paths": pipeline.model_paths,
        "default_mode": config.DEFAULT_MODE,
        "defaults": pipeline.defaults,
        "mode_defaults": pipeline.mode_defaults,
        "inference_features": {
            "markdown_clean": config.ENABLE_MARKDOWN_CLEAN,
            "query_expansion": config.ENABLE_BM25_QUERY_EXPANSION,
            "soft_gating": config.ENABLE_SOFT_GATING,
            "soft_gate_token_threshold": config.SOFT_GATE_TOKEN_THRESHOLD,
            "soft_gate_max_floor": config.SOFT_GATE_MAX_FLOOR,
            "soft_gate_ratio": config.SOFT_GATE_RATIO,
            "calibration_available": cal is not None,
            "calibration_thresholds": (cal or {}).get("calibrated_thresholds", {}),
        },
        "presets": config.DEFAULT_PRESETS,
    }


@app.post("/api/analyze/text")
async def analyze_text(req: TextAnalyzeRequest):
    if not req.context.strip() or not req.response.strip():
        raise HTTPException(status_code=400, detail="Vui lòng nhập đầy đủ cả Context và Response.")

    if not any([pipeline.available_models["deberta_sentence"], pipeline.available_models["bert"]]):
        raise HTTPException(
            status_code=503,
            detail="Backend chưa nạp được mô hình Giai đoạn 1 nào.",
        )

    t0 = time.perf_counter()
    sent_items = pipeline.splitter.split(req.response, clean_markdown=config.ENABLE_MARKDOWN_CLEAN)
    if not sent_items:
        raise HTTPException(status_code=400, detail="Không tách được câu hợp lệ nào từ LLM Response.")

    try:
        sentences = pipeline.analyze_sentences(
            context=req.context,
            sentence_items=sent_items,
            task_type=req.task_type,
            mode=req.mode,
            alpha=req.alpha,
            sent_threshold=req.sent_threshold,
            token_threshold=req.token_threshold,
            prefetch_all_spans=True,
            query_expansion=req.query_expansion,
            soft_gating=req.soft_gating,
            use_calibration=req.use_calibration,
        )
    except Exception as exc:
        logger.exception("Lỗi khi phân tích văn bản")
        raise HTTPException(status_code=500, detail=f"Lỗi xử lý mô hình: {exc}") from exc

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "elapsed_sec": elapsed,
        "device": "cuda" if pipeline.device.type == "cuda" else "cpu",
        "calibrated": bool(req.use_calibration and pipeline.calibration_params),
        "sentences": sentences,
    }


@app.post("/api/analyze/pdf")
async def analyze_pdf(
    pdf_mode: Literal["2A", "2B", "2C"] = Form("2A"),
    task_type: Literal["QA", "Summary", "Data2txt"] = Form("Summary"),
    mode: Literal["ensemble", "deberta", "bert"] = Form("deberta"),
    alpha: float = Form(1.00),
    sent_threshold: float = Form(0.10),
    token_threshold: float = Form(0.45),
    query_expansion: bool = Form(config.ENABLE_BM25_QUERY_EXPANSION),
    soft_gating: bool = Form(config.ENABLE_SOFT_GATING),
    use_calibration: bool = Form(False),
    target_file: UploadFile = File(...),
    source_file: Optional[UploadFile] = File(None),
    text_pages: str = Form(""),
    source_pages: str = Form(""),
    auto_split_heading: bool = Form(False),
):
    if not any([pipeline.available_models["deberta_sentence"], pipeline.available_models["bert"]]):
        raise HTTPException(
            status_code=503,
            detail="Backend chưa nạp được mô hình Giai đoạn 1 nào.",
        )

    if not target_file.filename or not target_file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Chỉ hỗ trợ tệp định dạng .pdf.")

    target_bytes = await target_file.read()
    source_bytes: Optional[bytes] = None
    if pdf_mode == "2C":
        if source_file is None or not source_file.filename or not source_file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Chế độ 2C yêu cầu chọn đủ cả Source PDF và Target PDF.")
        source_bytes = await source_file.read()

    effective_task = "Summary" if pdf_mode == "2A" else task_type
    t0 = time.perf_counter()

    try:
        source_context, sent_items, total_pages = prepare_pdf_inputs(
            pdf_mode=pdf_mode,
            target_bytes=target_bytes,
            splitter=pipeline.splitter,
            source_bytes=source_bytes,
            text_pages=text_pages,
            source_pages=source_pages,
            auto_split_heading=auto_split_heading,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not sent_items:
        raise HTTPException(status_code=400, detail="Không trích xuất được câu hợp lệ nào trong vùng cần kiểm tra.")

    try:
        sentences = pipeline.analyze_sentences(
            context=source_context,
            sentence_items=sent_items,
            task_type=effective_task,
            mode=mode,
            alpha=alpha,
            sent_threshold=sent_threshold,
            token_threshold=token_threshold,
            prefetch_all_spans=False,
            query_expansion=query_expansion,
            soft_gating=soft_gating,
            use_calibration=use_calibration,
        )
        job_id = uuid.uuid4().hex[:10]
        out_pdf_path = config.TEMP_JOBS_DIR / f"{job_id}.pdf"
        annotate_pdf_highlights(
            target_bytes=target_bytes,
            sentence_results=sentences,
            output_path=out_pdf_path,
            mode=mode,
        )
    except Exception as exc:
        logger.exception("Lỗi khi phân tích PDF")
        raise HTTPException(status_code=500, detail=f"Lỗi xử lý PDF: {exc}") from exc

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "job_id": job_id,
        "pdf_preview_url": f"/api/pdf/download/{job_id}?inline=true",
        "pdf_download_url": f"/api/pdf/download/{job_id}?inline=false",
        "total_pages": total_pages,
        "elapsed_sec": elapsed,
        "device": "cuda" if pipeline.device.type == "cuda" else "cpu",
        "calibrated": bool(use_calibration and pipeline.calibration_params),
        "sentences": sentences,
    }


@app.get("/api/pdf/download/{job_id}")
async def download_pdf(job_id: str, inline: bool = Query(False)):
    if not job_id.isalnum() or len(job_id) > 24:
        raise HTTPException(status_code=400, detail="Mã job_id không hợp lệ.")
    pdf_path: Path = config.TEMP_JOBS_DIR / f"{job_id}.pdf"
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy file PDF kết quả.")

    disposition = "inline" if inline else 'attachment; filename="checked_output.pdf"'
    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        headers={"Content-Disposition": disposition},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
