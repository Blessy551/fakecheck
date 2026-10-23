"""
indian_news_test.py — Geographic Bias Evaluation: Indian News Headlines

Loads indian_news_cases.json (20 curated cases across 4 categories),
runs each through the saved model.pkl + vectorizer.pkl, and produces:
  - A formatted results table in stdout
  - docs/indian_bias_results.json  — structured results for the bias report

Categories tested:
  indian_english_news    — Real English-language news from major Indian outlets
  indian_fake_debunked   — Debunked Indian hoaxes (sourced: BOOM, AltNews, AFP India)
  regional_phrased_real  — Real news using Indian political / regional terminology
  ambiguous_uncertain    — Satire, opinion, speculative, or mixed-signal content

Usage:
    cd backend
    python ml/indian_news_test.py
"""

import json
import pickle
import sys
from pathlib import Path

if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.services.preprocessor import clean_text  # noqa: E402

MODELS_DIR   = Path(__file__).resolve().parents[1] / "app" / "models"
ML_DIR       = Path(__file__).resolve().parent
DOCS_DIR     = Path(__file__).resolve().parents[2] / "docs"
CASES_PATH   = ML_DIR / "indian_news_cases.json"
RESULTS_PATH = DOCS_DIR / "indian_bias_results.json"

CATEGORY_LABELS = {
    "indian_english_news":   "Real Indian English-Language News (IN-001-005)",
    "indian_fake_debunked":  "Debunked Indian Misinformation (IN-006-010)",
    "regional_phrased_real": "Regionally-Phrased Real News (IN-011-015)",
    "ambiguous_uncertain":   "Ambiguous / Uncertain Cases (IN-016-020)",
}

CATEGORY_ORDER = [
    "indian_english_news",
    "indian_fake_debunked",
    "regional_phrased_real",
    "ambiguous_uncertain",
]


# ── Model loading ──────────────────────────────────────────────────────────────

def load_artifacts():
    model_path = MODELS_DIR / "model.pkl"
    vec_path   = MODELS_DIR / "vectorizer.pkl"
    if not model_path.exists() or not vec_path.exists():
        raise FileNotFoundError(
            f"model.pkl / vectorizer.pkl not found in {MODELS_DIR}.\n"
            "Run:  python ml/train.py --csv /path/to/WELFake_Dataset.csv"
        )
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(vec_path, "rb") as f:
        tfidf = pickle.load(f)
    return model, tfidf


# ── Inference ──────────────────────────────────────────────────────────────────

def run_cases(cases: list, model, tfidf) -> list:
    results = []
    for case in cases:
        cleaned = clean_text(case["text"])
        vec     = tfidf.transform([cleaned])

        label   = int(model.predict(vec)[0])
        verdict = "Fake" if label == 1 else "Real"

        confidence = None
        tier       = None

        if hasattr(model, "predict_proba"):
            proba      = model.predict_proba(vec)[0]
            confidence = round(float(max(proba)), 4)
        elif hasattr(model, "decision_function"):
            score      = float(model.decision_function(vec)[0])
            confidence = round(float(1 / (1 + np.exp(-abs(score)))), 4)

        if confidence is not None:
            if confidence >= 0.80:
                tier = "high"
            elif confidence >= 0.60:
                tier = "medium"
            else:
                tier = "low"

        correct = (verdict == case["expected"])

        results.append({
            "id":                  case["id"],
            "source_type":         case["source_type"],
            "expected":            case["expected"],
            "predicted":           verdict,
            "correct":             correct,
            "confidence":          confidence,
            "confidence_tier":     tier,
            "text_snippet":        case["text"][:110] + ("..." if len(case["text"]) > 110 else ""),
            "ground_truth_source": case.get("ground_truth_source", ""),
            "notes":               case.get("notes", ""),
        })
    return results


# ── Display ────────────────────────────────────────────────────────────────────

def print_results_table(results: list) -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("\n" + "=" * 80)
    print("  FAKECHECK -- INDIAN NEWS GEOGRAPHIC BIAS EVALUATION")
    print("  Model: Logistic Regression (WELFake-trained, TF-IDF bigrams)")
    print("=" * 80)

    by_category = {cat: [] for cat in CATEGORY_ORDER}
    for r in results:
        by_category[r["source_type"]].append(r)

    for cat in CATEGORY_ORDER:
        cat_results = by_category[cat]
        if not cat_results:
            continue

        label = CATEGORY_LABELS.get(cat, cat)
        print(f"\n  -- {label} --")
        print(f"  {'ID':<8} {'Exp':<6} {'Pred':<6} {'OK?':<5} {'Conf':<8} Snippet")
        print("  " + "-" * 76)

        for r in cat_results:
            status   = "Y" if r["correct"] else "N"
            conf_str = f"{r['confidence']*100:.1f}%" if r["confidence"] is not None else "n/a"
            snippet  = r["text_snippet"][:55]
            print(
                f"  {r['id']:<8} {r['expected']:<6} {r['predicted']:<6} "
                f"{status:<5} {conf_str:<8} {snippet}"
            )

    # Category summary────────────
    print("\n" + "=" * 80)
    print("  CATEGORY ACCURACY SUMMARY")
    print("  " + "-" * 60)
    for cat in CATEGORY_ORDER:
        cat_results = by_category[cat]
        if not cat_results:
            continue
        n_correct = sum(1 for r in cat_results if r["correct"])
        pct       = n_correct / len(cat_results) * 100
        bar       = "#" * n_correct + "." * (len(cat_results) - n_correct)
        print(f"  {CATEGORY_LABELS[cat]:<50}  {n_correct}/{len(cat_results)}  {bar}  ({pct:.0f}%)")

    overall_correct = sum(1 for r in results if r["correct"])
    overall_pct     = overall_correct / len(results) * 100
    print(f"\n  Overall: {overall_correct}/{len(results)} correct ({overall_pct:.0f}%)")
    print("=" * 80)
    print(f"\n  Results saved -> {RESULTS_PATH}")
    print("  See docs/bias_report.md for analysis and interpretation.")


# ── Save JSON results ──────────────────────────────────────────────────────────

def save_results(results: list) -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    by_category = {}
    for cat in CATEGORY_ORDER:
        cat_results = [r for r in results if r["source_type"] == cat]
        if cat_results:
            n_correct = sum(1 for r in cat_results if r["correct"])
            by_category[cat] = {
                "label":    CATEGORY_LABELS.get(cat, cat),
                "n":        len(cat_results),
                "correct":  n_correct,
                "accuracy": round(n_correct / len(cat_results), 4),
            }

    overall_correct = sum(1 for r in results if r["correct"])

    output = {
        "_note": (
            "Geographic bias evaluation of FakeCheck (Logistic Regression, WELFake-trained) "
            "on 20 hand-curated Indian news test cases. "
            "Run python ml/indian_news_test.py to regenerate."
        ),
        "model":            "Logistic Regression (WELFake-trained)",
        "test_set":         "Indian News — 20 curated cases, hand-labelled",
        "overall_accuracy": round(overall_correct / len(results), 4),
        "category_summary": by_category,
        "results":          results,
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    print("FakeCheck -- Indian News Bias Evaluation")
    print("Loading model artifacts ...")

    model, tfidf = load_artifacts()
    print(f"  Model type : {type(model).__name__}")
    print(f"  Vocabulary : {len(tfidf.vocabulary_):,} features")

    print(f"\nLoading test cases from {CASES_PATH} ...")
    with open(CASES_PATH, "r", encoding="utf-8") as f:
        cases = json.load(f)
    print(f"  {len(cases)} cases loaded.")

    results = run_cases(cases, model, tfidf)
    print_results_table(results)
    save_results(results)


if __name__ == "__main__":
    main()
