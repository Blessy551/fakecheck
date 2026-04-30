"""
cross_validate.py — 5-Fold Stratified Cross-Validation for FakeCheck

Produces three artefacts in backend/app/models/:
  cv_metrics.json        — per-fold + mean±std for Accuracy, Precision, Recall, F1
  confusion_matrix.png   — aggregate confusion matrix heatmap (sum across all folds)
  calibration_plot.png   — reliability diagram with probability histogram (10 bins)

Usage:
    cd backend
    python ml/cross_validate.py --csv /path/to/WELFake_Dataset.csv

Note: Full 5-fold CV on 72,134 articles takes ~20–30 minutes on a standard CPU.
TF-IDF config is identical to train.py so numbers are directly comparable.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive — safe for scripts and servers
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold

# Allow importing app.services.preprocessor from the ml/ subdirectory
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.services.preprocessor import clean_text  # noqa: E402

MODELS_DIR   = Path(__file__).resolve().parents[1] / "app" / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

N_SPLITS     = 5
RANDOM_STATE = 42


# ── Data loading & preprocessing ──────────────────────────────────────────────

def load_and_preprocess(csv_path: str):
    """Load WELFake CSV, clean text, return (X, y) arrays."""
    print(f"[1/4] Loading dataset from {csv_path} ...")
    df = pd.read_csv(csv_path)

    if df.columns[0] in ("", "Unnamed: 0"):
        df = df.drop(columns=[df.columns[0]])

    required = {"title", "text", "label"}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")

    df = df.dropna(subset=["title", "text", "label"]).copy()
    df["combined"] = df["title"] + " " + df["text"]

    print(f"    {len(df):,} rows after dropping nulls. Cleaning text ...")
    df["cleaned"] = df["combined"].apply(clean_text)
    print(f"    Done. {len(df):,} rows ready.\n")

    return df["cleaned"].values, df["label"].values


# ── Cross-validation core ──────────────────────────────────────────────────────

def run_cross_validation(X: np.ndarray, y: np.ndarray):
    """
    Run StratifiedKFold CV. TF-IDF is fit inside each fold to prevent
    data leakage — the vectorizer sees only training rows per fold.

    Returns:
        per_fold  — list of per-fold metric dicts
        agg_cm    — aggregate confusion matrix (sum of all fold CMs)
        all_y_true — concatenated true labels from all test folds
        all_y_prob — concatenated P(Fake) scores from all test folds
    """
    print(f"[2/4] Running {N_SPLITS}-fold stratified cross-validation ...")
    print("    Model  : Logistic Regression (C=1.0, lbfgs, max_iter=1000)")
    print("    TF-IDF : bigrams (1,2), max_features=50,000")
    print("    Folds  : StratifiedKFold, shuffle=True, random_state=42")
    print("    Estimated time: 20-30 min on a standard CPU.\n")

    skf          = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    clf_template = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", n_jobs=-1)

    per_fold   = []
    agg_cm     = np.zeros((2, 2), dtype=int)
    all_y_true = []
    all_y_prob = []

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        t0 = time.time()
        print(f"  Fold {fold_idx}/{N_SPLITS} — fitting ...")

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Fit vectorizer on train split only — no leakage
        tfidf       = TfidfVectorizer(ngram_range=(1, 2), max_features=50_000)
        X_train_vec = tfidf.fit_transform(X_train)
        X_test_vec  = tfidf.transform(X_test)

        clf = clone(clf_template)
        clf.fit(X_train_vec, y_train)

        preds = clf.predict(X_test_vec)
        # predict_proba gives [P(Real), P(Fake)]; we want P(Fake) = index of class 1
        classes    = clf.classes_.tolist()
        fake_idx   = classes.index(1) if 1 in classes else 1
        proba_fake = clf.predict_proba(X_test_vec)[:, fake_idx]

        acc  = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, zero_division=0)
        rec  = recall_score(y_test, preds, zero_division=0)
        f1   = f1_score(y_test, preds, zero_division=0)
        elapsed = time.time() - t0

        per_fold.append({
            "fold":       fold_idx,
            "accuracy":   round(float(acc),  4),
            "precision":  round(float(prec), 4),
            "recall":     round(float(rec),  4),
            "f1":         round(float(f1),   4),
            "train_size": int(len(train_idx)),
            "test_size":  int(len(test_idx)),
        })

        agg_cm     += confusion_matrix(y_test, preds)
        all_y_true.extend(y_test.tolist())
        all_y_prob.extend(proba_fake.tolist())

        print(
            f"    OK Fold {fold_idx}: "
            f"Acc={acc:.4f}  P={prec:.4f}  R={rec:.4f}  F1={f1:.4f}  "
            f"({elapsed:.0f}s)"
        )

    return per_fold, agg_cm, np.array(all_y_true), np.array(all_y_prob)


# ── Summary stats ──────────────────────────────────────────────────────────────

def compute_summary(per_fold: list):
    metrics = ["accuracy", "precision", "recall", "f1"]
    mean = {m: round(float(np.mean([f[m] for f in per_fold])), 4) for m in metrics}
    std  = {m: round(float(np.std( [f[m] for f in per_fold])), 4) for m in metrics}
    return mean, std


def print_summary(mean: dict, std: dict, per_fold: list) -> None:
    print("\n" + "=" * 68)
    print(f"  {'Metric':<14} {'Mean':>8}  {'+/-Std':>8}  {'Min':>8}  {'Max':>8}")
    print("=" * 68)
    for m in ["accuracy", "precision", "recall", "f1"]:
        vals = [f[m] for f in per_fold]
        print(
            f"  {m.capitalize():<14} {mean[m]:>8.4f}  "
            f"{std[m]:>8.4f}  {min(vals):>8.4f}  {max(vals):>8.4f}"
        )
    print("=" * 68)


# ── Plot: Confusion Matrix ─────────────────────────────────────────────────────

def save_confusion_matrix(cm: np.ndarray, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)

    classes    = ["Real (0)", "Fake (1)"]
    tick_marks = np.arange(len(classes))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(classes, fontsize=12)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(classes, fontsize=12)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, f"{cm[i, j]:,}",
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=13, fontweight="bold",
            )

    ax.set_ylabel("True Label", fontsize=12)
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_title(
        "Aggregate Confusion Matrix\n"
        "(5-Fold Stratified CV — WELFake, Logistic Regression)",
        fontsize=11, pad=12,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    confusion_matrix.png  -> {out_path}")


# ── Plot: Calibration Reliability Diagram ─────────────────────────────────────

def save_calibration_plot(y_true: np.ndarray, y_prob: np.ndarray, out_path: Path) -> None:
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="uniform")

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(6, 7), gridspec_kw={"height_ratios": [3, 1]}
    )

    # ── Reliability diagram ────────────────────────────────────────────────────
    ax1.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated", linewidth=1.5)
    ax1.plot(
        mean_pred, frac_pos,
        "s-", color="#4C72B0", label="Logistic Regression",
        linewidth=2, markersize=7,
    )
    ax1.fill_between(mean_pred, frac_pos, mean_pred, alpha=0.15, color="#4C72B0")
    ax1.set_ylabel("Fraction of positives (Fake)", fontsize=11)
    ax1.set_ylim([-0.05, 1.05])
    ax1.set_xlim([0.0, 1.0])
    ax1.set_title(
        "Calibration Reliability Diagram\n"
        "(5-Fold CV — WELFake, class 1 = Fake)",
        fontsize=11, pad=12,
    )
    ax1.legend(loc="upper left", fontsize=10)
    ax1.grid(True, alpha=0.3)

    # ── Probability histogram ──────────────────────────────────────────────────
    ax2.hist(y_prob, range=(0, 1), bins=20, color="#4C72B0", alpha=0.7, edgecolor="white")
    ax2.set_xlabel("Mean predicted probability (Fake)", fontsize=11)
    ax2.set_ylabel("Count", fontsize=10)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    calibration_plot.png   -> {out_path}")


# ── Save JSON ──────────────────────────────────────────────────────────────────

def save_cv_metrics(
    per_fold: list,
    mean: dict,
    std: dict,
    dataset_size: int,
    out_path: Path,
) -> None:
    data = {
        "_note": (
            "5-Fold Stratified Cross-Validation on the full WELFake dataset. "
            "TF-IDF fit inside each fold (no leakage). "
            "Model: Logistic Regression (C=1.0, lbfgs). "
            "Label 1 = Fake, Label 0 = Real."
        ),
        "method":       "StratifiedKFold",
        "n_splits":     N_SPLITS,
        "model":        "Logistic Regression",
        "tfidf":        "bigrams (1,2), max_features=50000",
        "dataset_size": dataset_size,
        "mean":         mean,
        "std":          std,
        "per_fold":     per_fold,
    }
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"    cv_metrics.json        -> {out_path}")


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="FakeCheck — 5-fold stratified cross-validation"
    )
    parser.add_argument("--csv", required=True, help="Path to WELFake_Dataset.csv")
    args = parser.parse_args()

    X, y = load_and_preprocess(args.csv)

    per_fold, agg_cm, all_y_true, all_y_prob = run_cross_validation(X, y)
    mean, std = compute_summary(per_fold)

    print_summary(mean, std, per_fold)

    print("\n[3/4] Saving plots ...")
    save_confusion_matrix(agg_cm, MODELS_DIR / "confusion_matrix.png")
    save_calibration_plot(all_y_true, all_y_prob, MODELS_DIR / "calibration_plot.png")

    print("\n[4/4] Saving cv_metrics.json ...")
    save_cv_metrics(per_fold, mean, std, len(X), MODELS_DIR / "cv_metrics.json")

    print(
        "\nDONE  Cross-validation complete.\n"
        "    Run  python ml/indian_news_test.py  next for geographic bias evaluation."
    )


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
