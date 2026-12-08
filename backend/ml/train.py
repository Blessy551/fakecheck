"""
train.py — FakeCheck ML Training Script
Trains 4 classifiers on the WELFake dataset, prints a comparison table,
and pickles the best model (Logistic Regression) + vectorizer.

Usage:
    python train.py --csv /path/to/WELFake_Dataset.csv
"""

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

# Ensure the app package is importable when running from the ml/ directory
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.services.preprocessor import clean_text  # noqa: E402

MODELS_DIR = Path(__file__).resolve().parents[1] / "app" / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset(csv_path: str) -> pd.DataFrame:
    print(f"[1/5] Loading dataset from {csv_path} ...")
    df = pd.read_csv(csv_path)

    # WELFake columns: (unnamed serial), title, text, label
    # Rename the serial column if present
    if df.columns[0] in ("", "Unnamed: 0"):
        df = df.drop(columns=[df.columns[0]])

    required = {"title", "text", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")

    print(f"    Loaded {len(df):,} rows.")
    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    print("[2/5] Dropping nulls and preprocessing text ...")
    df = df.dropna(subset=["title", "text"])
    df = df.copy()
    df["combined"] = df["title"] + " " + df["text"]
    df["cleaned"] = df["combined"].apply(clean_text)
    print(f"    {len(df):,} rows after cleaning.")
    return df


def vectorize(df: pd.DataFrame):
    print("[3/5] Vectorizing with TF-IDF bigrams (ngram_range=(1,2), max_features=50,000) ...")
    X = df["cleaned"].values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=50_000)
    X_train_vec = tfidf.fit_transform(X_train)
    X_test_vec = tfidf.transform(X_test)

    print(f"    Train: {X_train_vec.shape}, Test: {X_test_vec.shape}")
    return tfidf, X_train_vec, X_test_vec, y_train, y_test


def train_and_evaluate(X_train, X_test, y_train, y_test):
    print("[4/5] Training all 4 models ...")

    candidates = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, C=1.0, solver="lbfgs", n_jobs=-1
        ),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Linear SVC": LinearSVC(max_iter=1000),
        "Passive Aggressive": PassiveAggressiveClassifier(max_iter=1000),
    }

    results = {}
    trained = {}

    for name, clf in candidates.items():
        t0 = time.time()
        clf.fit(X_train, y_train)
        elapsed = time.time() - t0

        preds = clf.predict(X_test)
        results[name] = {
            "Accuracy": accuracy_score(y_test, preds),
            "Precision": precision_score(y_test, preds, zero_division=0),
            "Recall": recall_score(y_test, preds, zero_division=0),
            "F1": f1_score(y_test, preds, zero_division=0),
            "TrainTime": elapsed,
        }
        trained[name] = clf
        print(f"    ✓ {name} — F1: {results[name]['F1']:.4f}  ({elapsed:.1f}s)")

    return results, trained


def print_comparison_table(results: dict):
    print("\n" + "=" * 72)
    print(f"{'Model':<30} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>7}")
    print("=" * 72)
    for name, m in results.items():
        print(
            f"{name:<30} {m['Accuracy']:>9.4f} {m['Precision']:>10.4f} "
            f"{m['Recall']:>8.4f} {m['F1']:>7.4f}"
        )
    print("=" * 72)

    best_name = max(results, key=lambda k: results[k]["F1"])
    print(f"\n★  Best model: {best_name}  (F1 = {results[best_name]['F1']:.4f})\n")
    return best_name


def save_artifacts(models: dict, tfidf, best_name: str):
    print("[5/5] Saving model and vectorizer ...")
    vec_path = MODELS_DIR / "vectorizer.pkl"

    # Primary model (always Logistic Regression for explainability)
    model_path = MODELS_DIR / "model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(models[best_name], f)
    print(f"    model.pkl      → {model_path}")

    tfidf.stop_words_ = None  # drop ~6M discarded n-grams (not used by transform); keeps vectorizer.pkl ~2 MB not ~110 MB
    with open(vec_path, "wb") as f:
        pickle.dump(tfidf, f)
    print(f"    vectorizer.pkl → {vec_path}")

    # Individual model files for multi-model comparison at inference time
    _extra = {
        "Logistic Regression":     "model_lr.pkl",
        "Multinomial Naive Bayes": "model_nb.pkl",
        "Linear SVC":              "model_svc.pkl",
        "Passive Aggressive":      "model_pa.pkl",
    }
    for model_name, filename in _extra.items():
        if model_name in models:
            p = MODELS_DIR / filename
            with open(p, "wb") as f:
                pickle.dump(models[model_name], f)
            print(f"    {filename:<20} → {p}")

    print(f"\n✅  Training complete. Best model: {best_name}  |  TF-IDF: bigrams (1,2), max_features=50,000")


def main():
    parser = argparse.ArgumentParser(description="FakeCheck — train ML pipeline")
    parser.add_argument("--csv", required=True, help="Path to WELFake_Dataset.csv")
    args = parser.parse_args()

    df = load_dataset(args.csv)
    df = preprocess(df)
    tfidf, X_train, X_test, y_train, y_test = vectorize(df)
    results, trained = train_and_evaluate(X_train, X_test, y_train, y_test)
    best_name = print_comparison_table(results)

    # Always use Logistic Regression per spec (explainability via coefficients)
    preferred = "Logistic Regression"
    chosen_name = preferred if preferred in trained else best_name
    save_artifacts(trained, tfidf, chosen_name)


if __name__ == "__main__":
    main()
