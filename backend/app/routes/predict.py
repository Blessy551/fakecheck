"""
routes/predict.py — Prediction endpoints.

Accepts:
  - POST /api/predict          JSON body   { "text": "article content..." }
  - POST /api/predict/pdf      Multipart   file field named 'pdf' (max 5 MB)
  - POST /api/predict/url      JSON body   { "url": "https://..." }

Rate limit: 10 requests / minute / IP  (via slowapi)
"""

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from slowapi import Limiter
from slowapi.util import get_remote_address

from app.services.pdf_parser import extract_text_from_pdf
from app.services.predictor import predict
from app.services.url_scraper import scrape_article

router = APIRouter(prefix="/api")

limiter = Limiter(key_func=get_remote_address)

MAX_PDF_BYTES = 5 * 1024 * 1024   # 5 MB
MIN_TEXT_CHARS = 20


class TextInput(BaseModel):
    text: str


class UrlInput(BaseModel):
    url: str


# ── JSON text input ──────────────────────────────────────────────────────────

@router.post("/predict")
@limiter.limit("10/minute")
async def predict_text(request: Request, body: TextInput):
    text = body.text.strip()
    if len(text) < MIN_TEXT_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"Text is too short. Please provide at least {MIN_TEXT_CHARS} characters.",
        )
    try:
        result = predict(text)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    return JSONResponse(content=result)


# ── PDF upload ───────────────────────────────────────────────────────────────

@router.post("/predict/pdf")
@limiter.limit("10/minute")
async def predict_pdf(request: Request, pdf: UploadFile = File(...)):
    # Validate MIME / extension
    if pdf.content_type not in ("application/pdf",) and not (
        pdf.filename or ""
    ).lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    raw = await pdf.read()

    if len(raw) > MAX_PDF_BYTES:
        raise HTTPException(
            status_code=400,
            detail="PDF exceeds the 5 MB size limit. Please upload a smaller file.",
        )

    try:
        text = extract_text_from_pdf(raw)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if len(text) < MIN_TEXT_CHARS:
        raise HTTPException(
            status_code=400,
            detail="Could not extract enough text from the PDF.",
        )

    try:
        # BUG-04 fix: pass extracted_text so it appears in the response
        result = predict(text, extracted_text=text)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    return JSONResponse(content=result)


# ── URL scraping ─────────────────────────────────────────────────────────────

@router.post("/predict/url")
@limiter.limit("10/minute")
async def predict_url(request: Request, body: UrlInput):
    """Scrape a news article URL and run prediction on its text content."""
    url = body.url.strip()
    if not url:
        raise HTTPException(status_code=422, detail="URL must not be empty.")

    try:
        article_text, source_metadata = scrape_article(url)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Could not fetch article: {str(e)[:200]}")

    if len(article_text) < MIN_TEXT_CHARS:
        raise HTTPException(
            status_code=422,
            detail="Extracted article text is too short to analyse.",
        )

    try:
        result = predict(article_text, extracted_text=article_text)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    result["source_metadata"] = source_metadata
    return JSONResponse(content=result)
