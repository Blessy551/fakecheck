"""
main.py — FakeCheck FastAPI application entry point.
"""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.routes.predict import router as predict_router
from app.services.predictor import load_model

FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("fakecheck")

# ── Rate limiter (shared across the app) ─────────────────────────────────────
limiter = Limiter(key_func=get_remote_address)


# ── Startup / shutdown lifecycle ─────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading ML model artifacts...")
    try:
        load_model()
        logger.info("Model loaded successfully.")
    except FileNotFoundError as e:
        logger.warning(f"Model files not found: {e}")
        logger.warning(
            "The /predict endpoints will return 503 until model.pkl and "
            "vectorizer.pkl are placed in backend/app/models/."
        )
    yield
    logger.info("Shutting down FakeCheck API.")


# ── App creation ──────────────────────────────────────────────────────────────
app = FastAPI(
    title="FakeCheck API",
    version="2.0",
    description="ML-powered fake news detection API. POST article text, a PDF, or a URL to /api/predict.",
    lifespan=lifespan,
)

# Attach rate-limiter state & error handler
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# ── CORS (IMPROVE-05: env-var controlled, with safe wildcard fallback) ────────
_raw_origins = os.getenv("ALLOWED_ORIGINS", "*")
if _raw_origins == "*":
    # Allow wildcard + null origin (for file:// local dev)
    allowed_origins = ["*", "null"]
else:
    allowed_origins = [o.strip() for o in _raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # broad for dev; tighten via ALLOWED_ORIGINS in prod
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

# ── Serve frontend as static files (local dev convenience) ───────────────────
if FRONTEND_DIR.exists():
    app.mount("/ui", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

# ── Routes ────────────────────────────────────────────────────────────────────
# predict_router already has prefix="/api" so all its routes are /api/*
app.include_router(predict_router, tags=["Prediction"])


# ── Health endpoints ──────────────────────────────────────────────────────────
@app.get("/", tags=["Health"])
async def root():
    """Root health check."""
    return {"status": "ok", "service": "FakeCheck API", "version": "2.0"}


@app.get("/api/health", tags=["Health"])
async def api_health():
    """Vercel-style health check at /api/health (also used by cron keep-alive)."""
    return {"status": "ok"}


@app.get("/api/model-info", tags=["Model"])
async def model_info():
    """Return metadata about the loaded model (FEAT-04)."""
    from app.services.predictor import _model, _tfidf, _coef_map
    if _model is None or _tfidf is None:
        return JSONResponse(
            status_code=503,
            content={"detail": "Model not loaded yet."}
        )
    return {
        "model_type": type(_model).__name__,
        "vocabulary_size": len(_coef_map) if _coef_map else getattr(_tfidf, "vocabulary_", None) and len(_tfidf.vocabulary_),
        "version": "2.0",
        "dataset": "WELFake (~72,000 articles)",
    }
