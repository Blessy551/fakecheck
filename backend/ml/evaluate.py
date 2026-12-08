"""
evaluate.py — Standalone evaluation helper.
Load saved .pkl files and run a quick sanity check on sample texts.

Usage:
    python evaluate.py
"""

import pickle
import sys
from pathlib import Path

if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.services.preprocessor import clean_text  # noqa: E402

MODELS_DIR = Path(__file__).resolve().parents[1] / "app" / "models"

SAMPLES = [
    (
        "Scientists confirm vaccine prevents disease with 95% efficacy in peer-reviewed trial",
        "Real",
    ),
    (
        "BREAKING: Government secretly putting mind control chips in COVID vaccines — SHARE before they delete this!",
        "Fake",
    ),
    (
        "NASA announces new mission to explore Jupiter's moon Europa for signs of life",
        "Real",
    ),
    (
        "Celebrities are reptilians — leaked documents prove globalist agenda exposed",
        "Fake",
    ),
]


def load_artifacts():
    with open(MODELS_DIR / "model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(MODELS_DIR / "vectorizer.pkl", "rb") as f:
        tfidf = pickle.load(f)
    return model, tfidf


def main():
    print("FakeCheck — Sanity Evaluation\n" + "=" * 50)
    model, tfidf = load_artifacts()
    print(f"Model type : {type(model).__name__}")
    print(f"Vocabulary : {len(tfidf.vocabulary_):,} features\n")

    for text, expected in SAMPLES:
        cleaned = clean_text(text)
        vec = tfidf.transform([cleaned])
        pred_label = model.predict(vec)[0]
        verdict = "Fake" if pred_label == 1 else "Real"
        proba = ""
        if hasattr(model, "predict_proba"):
            p = model.predict_proba(vec)[0]
            proba = f"  (confidence: {max(p):.2%})"

        status = "✓" if verdict == expected else "✗"
        print(f"  {status} [{verdict}]{proba}")
        print(f"    → {text[:80]}...")
        print()

    print("Sanity check complete.")


if __name__ == "__main__":
    main()
