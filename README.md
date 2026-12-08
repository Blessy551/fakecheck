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
| Logistic Regression     | 0.9514   | 0.9467    | 0.9578 | 0.9522 |
| Linear SVC              | 0.9692   | 0.9647    | 0.9747 | 0.9696 |
| Passive Aggressive      | 0.9681   | 0.9633    | 0.9740 | 0.9686 |
| Multinomial Naive Bayes | 0.8816   | 0.8657    | 0.9062 | 0.8855 |

> Evaluated on a 20% held-out split of WELFake (71,537 articles after dropping rows with a null title or text; Hugging Face copy `davanstrien/WELFake`), TF-IDF bigrams (1,2), max_features=50,000. Selected model is Logistic Regression for coefficient-level explainability; it is not the top scorer on this split (Linear SVC and Passive Aggressive are higher).

### Cross-Validation Results (5-Fold Stratified CV)

Run to generate:
```bash
cd backend
python ml/cross_validate.py --csv /path/to/WELFake_Dataset.csv
```

Outputs `backend/app/models/cv_metrics.json`, `confusion_matrix.png`, and `calibration_plot.png`.

| Metric    | Mean (5-Fold) | ± Std   |
|-----------|---------------|---------|
| Accuracy  | 0.9551        | 0.0012  |
| Precision | 0.9513        | 0.0026  |
| Recall    | 0.9613        | 0.0012  |
| F1        | 0.9563        | 0.0011  |

| Fold | Accuracy | Precision | Recall | F1     |
|------|----------|-----------|--------|--------|
| 1    | 0.9563   | 0.9519    | 0.9630 | 0.9575 |
| 2    | 0.9542   | 0.9500    | 0.9608 | 0.9554 |
| 3    | 0.9541   | 0.9495    | 0.9612 | 0.9554 |
| 4    | 0.9568   | 0.9561    | 0.9595 | 0.9578 |
| 5    | 0.9542   | 0.9488    | 0.9622 | 0.9555 |

> Logistic Regression only. Run on 71,537 rows (72,134 minus rows with a null title or text), using the Hugging Face copy of WELFake (`davanstrien/WELFake`). Precision/recall are for label 1 (Fake).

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
| Confidence calibration | Confidence scores are not calibrated probabilities. On WELFake itself the 5-fold CV reliability diagram (`backend/app/models/calibration_plot.png`) shows the model is somewhat *under*confident. On out-of-distribution text it can be strongly *over*confident: on the 20 Indian news cases mean confidence was 0.82 against 40% accuracy (see [docs/bias_report.md](docs/bias_report.md)). A 95% confidence result does not mean 95% certainty of ground truth. |

> **Always cross-verify** results with Snopes, FactCheck.org, or AFP Fact Check before drawing conclusions.

---

## Known Gotchas

| Issue | Fix |
|---|---|
| NLTK data missing on Vercel | `nltk.download()` inside `try/except` at startup (already in `preprocessor.py`) |
| `.pkl` too large | `maxLambdaSize: 50mb` in `backend/vercel.json` |
| CORS blocked | `CORSMiddleware(allow_origins=["*"])` in `main.py` |
| Scanned PDF | Detected in `pdf_parser.py` → returns 400 with friendly message |
