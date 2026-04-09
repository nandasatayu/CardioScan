"""
backend/api/schemas.py
Pydantic v2 request and response models for all API endpoints.
"""

from __future__ import annotations
from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field


# ─────────────────────────────────────────────────────────────────────
# Request models
# ─────────────────────────────────────────────────────────────────────

class PatientInfo(BaseModel):
    firstName: str = Field(default="Patient", max_length=80)
    lastName: str = Field(default="", max_length=80)
    age: str = Field(default="—", max_length=10)
    sex: Literal["male", "female", "other", "—"] = "—"
    pid: str = Field(default="", max_length=40)
    doc: str = Field(default="—", max_length=120)
    conditions: str = Field(default="None reported", max_length=500)


# ─────────────────────────────────────────────────────────────────────
# Response models
# ─────────────────────────────────────────────────────────────────────

class ClassPrediction(BaseModel):
    label: str
    label_full: str
    probability: float
    uncertainty: float
    predicted: bool
    confidence_pct: float
    uncertainty_pct: float


class AnalysisResponse(BaseModel):
    report_id: str
    timestamp: datetime
    patient: PatientInfo
    predictions: list[ClassPrediction]
    top_finding: str
    risk_level: Literal["LOW", "MODERATE", "HIGH"]
    risk_pct: float
    signal_shape: list[int]
    pdf_url: str | None = None
    status: Literal["success", "error"] = "success"
    message: str = "Analysis complete"


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    version: str
    timestamp: datetime


class ErrorResponse(BaseModel):
    status: str = "error"
    message: str
    detail: str | None = None