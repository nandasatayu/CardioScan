"""
backend/main.py
FastAPI application factory & entry point.

Run locally:
    uvicorn backend.main:app --reload --port 8000

Production:
    uvicorn backend.main:app --host 0.0.0.0 --port 8000 --workers 2
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger

from backend.api.routes import router
from backend.core.config import settings
from backend.models.inference import inference_engine


# ─────────────────────────────────────────────────────────────────────
# Lifespan (startup / shutdown)
# ─────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once on startup; release on shutdown."""
    logger.info("🫀 CardioScan backend starting…")
    inference_engine.load()

    # Ensure storage directories exist
    settings.upload_path.mkdir(parents=True, exist_ok=True)
    settings.reports_path.mkdir(parents=True, exist_ok=True)

    logger.success("✅ CardioScan backend ready.")
    yield
    logger.info("CardioScan backend shutting down.")


# ─────────────────────────────────────────────────────────────────────
# Application factory
# ─────────────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    app = FastAPI(
        title="CardioScan API",
        description=(
            "AI-powered arrhythmia detection API. "
            "Upload a 12-lead ECG and receive a diagnostic report."
        ),
        version=settings.report_system_version,
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # ── CORS ────────────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if settings.debug else ["http://localhost:8000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── API routes ──────────────────────────────────────────────────
    app.include_router(router)

    # ── Static files (frontend) ─────────────────────────────────────
    frontend_dir = Path("frontend/static")
    if frontend_dir.exists():
        app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

    # ── Frontend HTML pages ─────────────────────────────────────────
    templates_dir = Path("frontend/templates")

    @app.get("/", include_in_schema=False)
    async def serve_landing():
        page = templates_dir / "index.html"
        if page.exists():
            return FileResponse(str(page))
        return JSONResponse({"message": "CardioScan API", "docs": "/docs"})

    @app.get("/upload", include_in_schema=False)
    async def serve_upload():
        page = templates_dir / "upload.html"
        if page.exists():
            return FileResponse(str(page))
        return JSONResponse({"error": "Frontend not found"}, status_code=404)

    @app.get("/report", include_in_schema=False)
    async def serve_report():
        page = templates_dir / "report.html"
        if page.exists():
            return FileResponse(str(page))
        return JSONResponse({"error": "Frontend not found"}, status_code=404)

    # ── Global exception handler ────────────────────────────────────
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.error(f"Unhandled exception: {exc}")
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": "Internal server error"},
        )

    return app


# ─────────────────────────────────────────────────────────────────────
# Module-level app instance (for uvicorn)
# ─────────────────────────────────────────────────────────────────────
app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.debug,
        log_level="debug" if settings.debug else "info",
    )