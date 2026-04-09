"""
backend/core/config.py
Central configuration — reads from .env / environment variables.
"""
from pydantic_settings import BaseSettings
from pydantic import Field
from pathlib import Path


class Settings(BaseSettings):
    # ── Server ─────────────────────────────────
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    debug: bool = False
    environment: str = "production"

    # ── Model ──────────────────────────────────
    model_path: str = "backend/models/weights/ecg_resnet_model.pth"
    num_classes: int = 5
    mc_dropout_samples: int = 50
    confidence_threshold: float = 0.5

    # ── Upload ─────────────────────────────────
    max_upload_size_mb: int = 50
    upload_dir: str = "uploads"
    allowed_extensions: str = "png,jpg,jpeg,pdf,csv,xml,dat,hea"

    # ── Report ─────────────────────────────────
    reports_dir: str = "reports"
    report_clinic_name: str = "CardioScan Diagnostic Centre"
    report_system_version: str = "3.2"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

    @property
    def allowed_ext_set(self) -> set[str]:
        return {e.strip().lower() for e in self.allowed_extensions.split(",")}

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def upload_path(self) -> Path:
        p = Path(self.upload_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def reports_path(self) -> Path:
        p = Path(self.reports_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p


settings = Settings()