# FakeCheck — ML-Powered Fake News Detector

> **Team:** Abdul Razzaq · Aditya Reddy · Shashanka · Blessy Karen  
> **Version:** 1.0 · April 2026

FakeCheck lets anyone paste a news article (or upload a PDF) and instantly receive:
- ✅ / ❌ **Real / Fake** verdict
- **Confidence percentage**
- **Highlighted indicator words** (green = real signals, red = fake signals)
- **Model reasoning** in plain language
- **Links** to Snopes, FactCheck.org, AFP Fact Check

---

## Project Structure

```
fakecheck/
├── backend/
│   ├── app/
│   │   ├── main.py              ← FastAPI entry point
│   │   ├── routes/predict.py   ← POST /predict + POST /predict/pdf
│   │   ├── services/
│   │   │   ├── predictor.py    ← Inference + explainability
│   │   │   ├── preprocessor.py ← Text cleaning pipeline
│   │   │   └── pdf_parser.py   ← PDF text extraction
│   │   └── models/             ← model.pkl + vectorizer.pkl (generated)
│   ├── ml/
│   │   ├── train.py            ← Train all 4 models, pickle best
│   │   └── evaluate.py         ← Sanity check on sample texts
│   ├── requirements.txt
│   └── vercel.json
├── frontend/
│   ├── index.html              ← Input page
│   ├── result.html             ← Results page
│   ├── css/styles.css
│   └── js/
│       ├── app.js              ← API calls + result rendering
│       └── history.js          ← Session history helpers
└── vercel.json
```

---

## Setup & Run (Local Dev)

### 1. Train the Model (Phase 1)

Download **WELFake_Dataset.csv** from [Kaggle](https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification) and run:

```bash
cd backend
pip install -r requirements.txt
python ml/train.py --csv /path/to/WELFake_Dataset.csv
```

This will:
- Train Logistic Regression, Naive Bayes, Linear SVC, Passive Aggressive
- Print a comparison table
- Save `app/models/model.pkl` and `app/models/vectorizer.pkl`

Sanity-check:
```bash
python ml/evaluate.py
```

### 2. Start the API (Phase 2)

```bash
cd backend
uvicorn app.main:app --reload --port 8000
```

- Health check: `GET http://localhost:8000/`
- API docs:     `http://localhost:8000/docs`

### 3. Open the Frontend (Phase 3)

Open `frontend/index.html` in your browser (no build step needed).

> If running locally, the `API_BASE` in `frontend/js/app.js` is already set to `http://localhost:8000`.

---

## API Reference

### `POST /predict`
```json
// Request body
{ "text": "Full article text here..." }

// Response
{
  "verdict":    "Fake",
  "confidence": 0.94,
  "top_words":  [
    { "word": "breaking", "weight": 0.82, "direction": "fake" }
  ],
  "reasoning":  "This article contains high-frequency sensationalist terms...",
  "warning":    "AI tools are not 100% accurate..."
}
```

### `POST /predict/pdf`
- `multipart/form-data` with field `pdf` (max 5 MB)
- Returns same shape as above

### `GET /`
```json
{ "status": "ok", "service": "FakeCheck API", "version": "1.0" }
```

---

## Expected Model Performance

| Model                    | Accuracy | Notes                              |
|--------------------------|----------|------------------------------------|
| Logistic Regression      | ~97–98%  | **Default** — explainable via coef |
| Linear SVC               | ~97–98%  | Fast at inference                  |
| Passive Aggressive       | ~96–97%  | Strong, good for streaming         |
| Multinomial Naive Bayes  | ~93–95%  | Fastest, lower ceiling             |

---

## Deployment (Vercel)

1. Push monorepo to GitHub
2. Import to [vercel.com](https://vercel.com) → set root to `/`
3. Vercel auto-detects `vercel.json` and builds both frontend + backend
4. Test: `https://your-app.vercel.app/api/health`

---

## Known Gotchas

| Issue | Fix |
|---|---|
| NLTK data missing on Vercel | `nltk.download()` inside `try/except` at startup (already in `preprocessor.py`) |
| `.pkl` too large | `maxLambdaSize: 50mb` in `backend/vercel.json` |
| CORS blocked | `CORSMiddleware(allow_origins=["*"])` in `main.py` |
| Scanned PDF | Detected in `pdf_parser.py` → returns 400 with friendly message |
