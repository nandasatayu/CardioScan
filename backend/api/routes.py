"""
backend/api/routes.py
All FastAPI route handlers.

Endpoints
─────────
GET  /health                 — liveness + model status
POST /api/analyse            — upload ECG + patient JSON → analysis + PDF
GET  /api/report/{report_id} — download the generated PDF
GET  /                       — serve landing page (index.html)
GET  /upload                 — serve upload page
GET  /report                 — serve report page
"""

from __future__ import annotations

import json
import uuid
import shutil
import traceback
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, File, Form, UploadFile, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from loguru import logger

from backend.api.schemas import (
    AnalysisResponse, ClassPrediction, HealthResponse,
    ErrorResponse, PatientInfo,
)
from backend.core.config import settings
from backend.core.preprocessing import load_ecg_signal
from backend.core.report_generator import generate_pdf_report
from backend.models.inference import inference_engine

router = APIRouter()


# ─────────────────────────────────────────────────────────────────────
# Health
# ─────────────────────────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Liveness probe and model status."""
    import torch
    device = str(getattr(inference_engine, "device", "not loaded"))
    return HealthResponse(
        status="ok",
        model_loaded=inference_engine._loaded,
        device=device,
        version=settings.report_system_version,
        timestamp=datetime.utcnow(),
    )


# ─────────────────────────────────────────────────────────────────────
# Main analysis endpoint
# ─────────────────────────────────────────────────────────────────────

@router.post("/api/analyse", response_model=AnalysisResponse, tags=["Analysis"])
async def analyse_ecg(
    file: UploadFile = File(..., description="ECG file (PNG/JPG/PDF/CSV/DAT/XML)"),
    patient: str = Form(
        default="{}",
        description="JSON string of PatientInfo fields",
    ),
):
    """
    Main pipeline endpoint.

    1. Validate & save uploaded file.
    2. Parse patient metadata from form JSON.
    3. Load & preprocess ECG signal.
    4. Run MC-Dropout inference.
    5. Generate PDF report.
    6. Return structured JSON response.
    """

    # ── 1. Validate file ────────────────────────────────────────────
    ext = Path(file.filename or "file.bin").suffix.lower().lstrip(".")
    if ext not in settings.allowed_ext_set:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '.{ext}'. "
                   f"Allowed: {', '.join(sorted(settings.allowed_ext_set))}",
        )

    # ── 2. Save to disk ─────────────────────────────────────────────
    report_id = f"REP-{datetime.now().year}-{uuid.uuid4().hex[:8].upper()}"
    upload_dir = settings.upload_path / report_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    save_path = upload_dir / file.filename

    content = await file.read()
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Max allowed: {settings.max_upload_size_mb} MB.",
        )

    save_path.write_bytes(content)
    logger.info(f"[{report_id}] Saved upload: {save_path} ({len(content)//1024} KB)")

    # ── 3. Parse patient metadata ───────────────────────────────────
    try:
        patient_dict = json.loads(patient)
        patient_obj = PatientInfo(**patient_dict)
        if not patient_obj.pid:
            patient_obj.pid = report_id
    except Exception as exc:
        logger.warning(f"Patient JSON parse error: {exc}; using defaults.")
        patient_obj = PatientInfo(pid=report_id)

    # ── 4. Preprocess ───────────────────────────────────────────────
    try:
        signal = load_ecg_signal(save_path)
    except Exception as exc:
        logger.error(f"[{report_id}] Preprocessing failed: {exc}")
        raise HTTPException(
            status_code=422,
            detail=f"Could not process ECG file: {exc}",
        )

    # ── 5. Model inference ──────────────────────────────────────────
    try:
        mean, variance = inference_engine.predict(signal)
        predictions_raw = inference_engine.decode_predictions(mean, variance)
        predictions = [ClassPrediction(**p) for p in predictions_raw]
    except Exception as exc:
        logger.error(f"[{report_id}] Inference failed: {traceback.format_exc()}")
        raise HTTPException(
            status_code=500,
            detail=f"Model inference failed: {exc}",
        )

    # ── 6. Generate PDF ─────────────────────────────────────────────
    pdf_url: str | None = None
    try:
        pdf_path = generate_pdf_report(
            patient=patient_obj.model_dump(),
            predictions=predictions_raw,
            signal=signal,
            report_id=report_id,
        )
        pdf_url = f"/api/report/{report_id}"
        logger.success(f"[{report_id}] PDF saved: {pdf_path}")
    except Exception as exc:
        logger.warning(f"[{report_id}] PDF generation failed: {exc}. Continuing.")

    # ── 7. Compute top-level risk ───────────────────────────────────
    top = predictions[0]
    risk_pct = top.confidence_pct
    risk_level = (
        "HIGH" if risk_pct > 60 else
        "MODERATE" if risk_pct > 40 else
        "LOW"
    )

    # Don't flag NORM as high risk
    if top.label == "NORM":
        risk_level = "LOW"
        risk_pct = 100 - risk_pct  # confidence in being normal → low risk

    top_finding = top.label_full if top.predicted else "No significant finding"

    logger.info(
        f"[{report_id}] Done. Top={top.label} ({top.confidence_pct}%) "
        f"Risk={risk_level}"
    )

    return AnalysisResponse(
        report_id=report_id,
        timestamp=datetime.utcnow(),
        patient=patient_obj,
        predictions=predictions,
        top_finding=top_finding,
        risk_level=risk_level,
        risk_pct=risk_pct,
        signal_shape=list(signal.shape),
        pdf_url=pdf_url,
    )


# ─────────────────────────────────────────────────────────────────────
# PDF download
# ─────────────────────────────────────────────────────────────────────

@router.get("/api/report/{report_id}", tags=["Report"])
async def download_report(report_id: str):
    """Stream the generated PDF report."""
    # Sanitise
    report_id = report_id.replace("..", "").replace("/", "")
    pdf_path = settings.reports_path / f"{report_id}.pdf"

    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="Report not found.")

    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename=f"CardioScan_{report_id}.pdf",
        headers={"Content-Disposition": f'attachment; filename="CardioScan_{report_id}.pdf"'},
    )


# ─────────────────────────────────────────────────────────────────────
# List reports (optional utility endpoint)
# ─────────────────────────────────────────────────────────────────────

@router.get("/api/reports", tags=["Report"])
async def list_reports():
    """List all generated report IDs."""
    reports_dir = settings.reports_path
    pdfs = sorted(reports_dir.glob("*.pdf"), key=lambda p: p.stat().st_mtime, reverse=True)
    return {
        "count": len(pdfs),
        "reports": [p.stem for p in pdfs[:50]],
    }