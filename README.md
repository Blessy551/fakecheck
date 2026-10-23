# FakeCheck — ML-Powered Fake News Detector

> **Team:** Abdul Razzaq · Aditya Reddy · Shashanka · Blessy Karen  
> **Version:** 2.0 · October 2026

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
│   │   ├── evaluate.py         ← Sanity check on sample texts
│   │   ├── cross_validate.py   ← 5-fold CV + confusion matrix + calibration plot
│   │   ├── indian_news_test.py ← Geographic bias evaluation (Indian news)
│   │   └── indian_news_cases.json ← 20 curated Indian news test cases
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

### `POST /api/predict` — Text
```json
// Request body
{ "text": "Full article text here..." }

// Response
{
  "verdict":              "Fake",
  "confidence":           0.9441,
  "confidence_tier":      "high",
  "top_words":            [
    { "word": "breaking", "contribution": 0.0812, "direction": "fake", "coef": 0.74, "tfidf": 0.109 }
  ],
  "word_count_breakdown": { "real_word_count": 12, "fake_word_count": 27, "total_known_words": 39 },
  "model_scores":         { "raw_label": 1, "prob_real": 0.0559, "prob_fake": 0.9441, "decision_score": 2.9131 },
  "score_breakdown":      { "shown_words_real_push": 0.019, "shown_words_fake_push": 0.431 },
  "model_metrics":        { "selected_algorithm": "Logistic Regression", "algorithms": [ ...] },
  "model_comparison":     [],
  "reasoning":            "The words 'breaking', 'secret', and 'exposed' had the strongest influence...",
  "warning":              "AI tools are not 100% accurate..."
}
```

### `POST /api/predict/pdf` — PDF Upload
- `multipart/form-data` with field `pdf` (max 5 MB, text-based PDFs only)
- Returns same shape as above, plus `extracted_text` field

### `POST /api/predict/url` — URL Scraping
```json
// Request body
{ "url": "https://www.bbc.com/news/article-title" }
// Returns same shape as above, plus source_metadata:
// { title, authors, publish_date, source_url, top_image }
```

### `GET /` — Root health check
```json
{ "status": "ok", "service": "FakeCheck API", "version": "2.0" }
```

### `GET /api/health` — Health check
```json
{ "status": "ok" }
```

### `GET /api/model-info` — Model metadata
```json
{ "model_type": "LogisticRegression", "vocabulary_size": 150000, "version": "2.0", "dataset": "WELFake (~72,000 articles)" }
```

---

## Model Performance (WELFake 20% test split)

| Model                   | Accuracy | Precision | Recall | F1     |
|-------------------------|----------|-----------|--------|--------|
| Logistic Regression     | 0.9416   | 0.9463    | 0.9430 | 0.9446 |
| Linear SVC              | 0.9387   | 0.9438    | 0.9399 | 0.9418 |
| Passive Aggressive      | 0.9352   | 0.9409    | 0.9354 | 0.9381 |
| Multinomial Naive Bayes | 0.9184   | 0.9301    | 0.9067 | 0.9183 |

> Evaluated on a 20% held-out split of WELFake (72,134 articles). Selected model is Logistic Regression for coefficient-level explainability.

### Cross-Validation Results (5-Fold Stratified CV)

Run to generate:
```bash
cd backend
python ml/cross_validate.py --csv /path/to/WELFake_Dataset.csv
```

Outputs `backend/app/models/cv_metrics.json`, `confusion_matrix.png`, and `calibration_plot.png`.

| Metric    | Mean (5-Fold) | ± Std   |
|-----------|---------------|---------|
| Accuracy  | *run script*  | —       |
| Precision | *run script*  | —       |
| Recall    | *run script*  | —       |
| F1        | *run script*  | —       |

> TF-IDF fit **inside each fold** (no data leakage). Confusion matrix and calibration reliability diagram are saved as PNG files in `backend/app/models/`.

---

## Deployment (Vercel)

1. Push monorepo to GitHub
2. Import to [vercel.com](https://vercel.com) → set root to `/`
3. Vercel auto-detects `vercel.json` and builds both frontend + backend
4. Test: `https://your-app.vercel.app/api/health`

---

## Limitations & Dataset Bias

| Limitation | Detail |
|---|---|
| Language | Model trained on English-only data. Non-English articles will produce unreliable results. |
| Geographic bias | WELFake contains predominantly US and Western European news sources. Indian regional news, local language publications, and non-Western political contexts are not represented in training data. See [docs/bias_report.md](docs/bias_report.md) for documented test results on 20 Indian news cases. |
| Temporal cutoff | Training data has a fixed cutoff. Emerging misinformation patterns, new events, or evolving language are not captured. |
| Domain | Model works best on general political, health, and social news. Highly technical domains (finance, science, sports) may not perform as well. |
| Confidence calibration | Logistic Regression on TF-IDF features can produce overconfident probability scores. A 95% confidence result does not mean 95% certainty of ground truth. |

> **Always cross-verify** results with Snopes, FactCheck.org, or AFP Fact Check before drawing conclusions.

---

## Known Gotchas

| Issue | Fix |
|---|---|
| NLTK data missing on Vercel | `nltk.download()` inside `try/except` at startup (already in `preprocessor.py`) |
| `.pkl` too large | `maxLambdaSize: 50mb` in `backend/vercel.json` |
| CORS blocked | `CORSMiddleware(allow_origins=["*"])` in `main.py` |
| Scanned PDF | Detected in `pdf_parser.py` → returns 400 with friendly message |
