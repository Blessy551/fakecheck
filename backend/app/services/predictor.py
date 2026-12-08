"""
predictor.py — ML inference + explainability engine (v2.1).

Key fix (v2.1):
    _get_top_words now ranks words by ACTUAL CONTRIBUTION = tfidf_weight × coefficient,
    not by raw coefficient alone.  This means a word with a small coefficient but high
    term-frequency in the document will rank appropriately, and the displayed weights
    reflect what truly moved the model's needle for THIS article.

Exposes:
    load_model()   — called once at app startup
    predict(text)  — returns the full JSON-ready dict
"""

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from app.services.preprocessor import clean_text, clean_tokens_with_spans

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

# Module-level singletons (populated by load_model())
_model: Any = None
_tfidf: Any = None
_metrics: dict = {}  # loaded from metrics.json

# Additional models for multi-model comparison (optional — only loaded if pkl exists)
_model_nb:  Any = None   # Multinomial Naive Bayes
_model_svc: Any = None   # Linear SVC
_model_pa:  Any = None   # Passive Aggressive

# Coefficient lookup: word → raw LR coefficient (used only for direction lookup)
_coef_map: dict[str, float] = {}



WARNING = (
    "AI tools are not 100% accurate. This result is a probabilistic estimate "
    "based on linguistic patterns, not a definitive fact-check. "
    "Always verify with trusted sources (Snopes, FactCheck.org, AFP Fact Check)."
)


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model() -> None:
    """Load .pkl artifacts into module globals. Call once at app startup."""
    global _model, _tfidf, _coef_map, _metrics, _model_nb, _model_svc, _model_pa

    model_path   = MODELS_DIR / "model.pkl"
    vec_path     = MODELS_DIR / "vectorizer.pkl"
    metrics_path = MODELS_DIR / "metrics.json"

    if not model_path.exists() or not vec_path.exists():
        raise FileNotFoundError(
            f"Model files not found in {MODELS_DIR}. "
            "Run backend/ml/train.py first to generate model.pkl and vectorizer.pkl."
        )

    with open(model_path, "rb") as f:
        _model = pickle.load(f)
    with open(vec_path, "rb") as f:
        _tfidf = pickle.load(f)

    if metrics_path.exists():
        with open(metrics_path, "r") as f:
            _metrics = json.load(f)

    # Load optional secondary models for comparison inference
    for attr, filename in [
        ("_model_nb",  "model_nb.pkl"),
        ("_model_svc", "model_svc.pkl"),
        ("_model_pa",  "model_pa.pkl"),
    ]:
        p = MODELS_DIR / filename
        if p.exists():
            with open(p, "rb") as f:
                globals()[attr] = pickle.load(f)

    _build_coef_index()


def _build_coef_index() -> None:
    """Pre-build word → coefficient lookup from Logistic Regression weights."""
    global _coef_map

    if not hasattr(_model, "coef_"):
        return  # non-LR model — skip

    feature_names: list[str] = _tfidf.get_feature_names_out().tolist()
    coefs: np.ndarray = _model.coef_[0]  # shape (n_features,)
    _coef_map = {word: float(coef) for word, coef in zip(feature_names, coefs)}


# ── Confidence tier ───────────────────────────────────────────────────────────

def get_confidence_tier(confidence: float) -> str:
    """Classify model confidence into human-readable tiers."""
    if confidence >= 0.80:
        return "high"
    elif confidence >= 0.60:
        return "medium"
    else:
        return "low"


# ── Main inference ────────────────────────────────────────────────────────────

def predict(text: str, extracted_text: str | None = None) -> dict:
    """
    Run inference on raw article text.

    Returns a JSON-ready dict with:
        verdict          — "Fake" | "Real"
        confidence       — float [0, 1]  (probability of predicted class)
        confidence_tier  — "high" | "medium" | "low"
        top_words        — list of word contribution dicts, sorted by actual impact
        model_scores     — all three raw LR outputs for full transparency
        score_breakdown  — net contribution totals from the shown words
        reasoning        — human-readable explanation string
        warning          — standard AI disclaimer
        extracted_text   — only present for PDF / URL inputs
    """
    if _model is None or _tfidf is None:
        raise RuntimeError("Model not loaded. Call load_model() first.")

    cleaned = clean_text(text)
    vec     = _tfidf.transform([cleaned])

    # ── Output 1: predict() — hard class label ────────────────────────────────
    label   = int(_model.predict(vec)[0])
    verdict = "Fake" if label == 1 else "Real"

    # ── Output 2: predict_proba() — class probabilities ──────────────────────
    if hasattr(_model, "predict_proba"):
        proba      = _model.predict_proba(vec)[0]
        classes    = _model.classes_.tolist()
        # classes_ is sorted: typically [0, 1] → [real_idx, fake_idx]
        # label 0 = Real, label 1 = Fake (matches `verdict` logic above)
        idx_real   = classes.index(0) if 0 in classes else 0
        idx_fake   = classes.index(1) if 1 in classes else 1
        prob_real  = round(float(proba[idx_real]), 4)
        prob_fake  = round(float(proba[idx_fake]), 4)
        confidence = float(max(proba))
    else:
        prob_real  = None
        prob_fake  = None
        confidence = 1.0

    # ── Output 3: decision_function() — raw linear score ─────────────────────
    # Positive score → class 1 (Fake); Negative score → class 0 (Real)
    if hasattr(_model, "decision_function"):
        raw_decision_score = float(_model.decision_function(vec)[0])
        if prob_real is None:
            # Fallback confidence via sigmoid when predict_proba unavailable
            confidence = float(1 / (1 + np.exp(-abs(raw_decision_score))))
    else:
        raw_decision_score = None

    confidence_tier = get_confidence_tier(confidence)

    # ── Compile model_scores (all three raw outputs for the UI) ───────────────
    model_scores = {
        "raw_label":       label,          # 0 = Real, 1 = Fake
        "prob_real":       prob_real,      # predict_proba output for class 0
        "prob_fake":       prob_fake,      # predict_proba output for class 1
        "decision_score":  round(raw_decision_score, 4) if raw_decision_score is not None else None,
        # Positive decision_score → model leans Fake; Negative → leans Real
        "decision_note":   (
            "Positive score means the model leans Fake; Negative means it leans Real."
            if raw_decision_score is not None else None
        ),
    }

    # ── Explainability: top words by ACTUAL CONTRIBUTION ─────────────────────
    # Contribution = TF-IDF weight in THIS document × model coefficient
    # Use the vectorizer's own analyzer so bigram features are included, not just single words
    input_tokens = set(_tfidf.build_analyzer()(cleaned))
    top_words = _get_top_words_by_contribution(input_tokens, vec)

    # ── Where each top term appears in the original text (for highlighting) ──
    highlights = _find_highlight_spans(text, top_words)

    # ── Full-article word direction count (ALL tokens, not just top 10) ────────
    word_count_breakdown = _count_all_word_directions(input_tokens, vec)

    # ── Score breakdown from the shown words ─────────────────────────────────
    net_real = round(sum(w["contribution"] for w in top_words if w["direction"] == "real"), 4)
    net_fake = round(sum(w["contribution"] for w in top_words if w["direction"] == "fake"), 4)
    score_breakdown = {
        "shown_words_real_push": net_real,
        "shown_words_fake_push": net_fake,
        "note": (
            "Contribution scores of the top influential words. "
            "The full model weighs all vocabulary — this reflects what moved the verdict most."
        ),
    }

    # ── Reasoning ─────────────────────────────────────────────────────────────
    reasoning = _generate_reasoning(top_words, verdict, net_real, net_fake)

    # ── Multi-model comparison ────────────────────────────────────────────────
    # Run each secondary model (if loaded) and record verdict + confidence.
    _secondary_models = [
        ("Multinomial Naive Bayes", _model_nb),
        ("Linear SVC",              _model_svc),
        ("Passive Aggressive",      _model_pa),
    ]
    model_comparison: list[dict] = []
    for sec_name, sec_model in _secondary_models:
        if sec_model is None:
            continue
        sec_label = int(sec_model.predict(vec)[0])
        sec_verdict = "Fake" if sec_label == 1 else "Real"
        # Prefer predict_proba; fall back to sigmoid of decision_function
        if hasattr(sec_model, "predict_proba"):
            sec_proba = sec_model.predict_proba(vec)[0]
            sec_confidence = round(float(max(sec_proba)), 4)
        elif hasattr(sec_model, "decision_function"):
            sec_score = float(sec_model.decision_function(vec)[0])
            sec_confidence = round(float(1 / (1 + np.exp(-abs(sec_score)))), 4)
        else:
            sec_confidence = 1.0
        model_comparison.append({
            "name":               sec_name,
            "verdict":            sec_verdict,
            "confidence":         sec_confidence,
            "agrees_with_primary": sec_verdict == verdict,
        })

    result = {
        "verdict":              verdict,
        "confidence":           round(confidence, 4),
        "confidence_tier":      confidence_tier,
        "top_words":            top_words,
        "highlights":           highlights,
        "word_count_breakdown": word_count_breakdown,
        "model_scores":         model_scores,
        "score_breakdown":      score_breakdown,
        "model_metrics":        _metrics if _metrics else None,
        "model_comparison":     model_comparison,
        "reasoning":            reasoning,
        "warning":              WARNING,
    }

    if extracted_text is not None:
        result["extracted_text"] = extracted_text

    return result


# ── Explainability helpers ────────────────────────────────────────────────────

def _get_top_words_by_contribution(input_tokens: set[str], vec, n: int = 10) -> list[dict]:
    """
    Return up to n words ranked by ACTUAL CONTRIBUTION = tfidf_weight × coefficient.

    Why this matters:
        - Raw coefficient = global importance learned from 72k articles.
        - TF-IDF weight  = how prominent that word is in THIS document.
        - Contribution   = how much that word actually moved the needle HERE.

    A word with coef=3.5 appearing once has lower contribution than a word
    with coef=1.2 that dominates a short article.
    """
    if not _coef_map or not hasattr(_model, "coef_"):
        return []

    vocab     = _tfidf.vocabulary_        # word → column index
    coefs     = _model.coef_[0]           # shape (n_features,)
    vec_arr   = vec.toarray()[0]          # shape (n_features,) — TF-IDF weights for this doc

    hits = []
    for token in input_tokens:
        idx = vocab.get(token)
        if idx is None:
            continue

        coef_val  = float(coefs[idx])
        tfidf_val = float(vec_arr[idx])

        if tfidf_val == 0.0:
            continue  # word not represented in this doc's TF-IDF

        # The signed contribution: positive → fake push (class 1 = Fake), negative → real push
        signed_contribution = coef_val * tfidf_val
        direction = "fake" if signed_contribution > 0 else "real"

        hits.append({
            "word":         token,
            # ── What the UI shows ──────────────────────────────────────────
            "contribution": round(abs(signed_contribution), 4),   # replaces old "weight"
            "direction":    direction,
            # ── Extra detail (shown in tooltip / model panel) ──────────────
            "coef":         round(abs(coef_val), 4),   # raw model coefficient
            "tfidf":        round(tfidf_val, 4),        # how prominent in this doc
        })

    # Sort by actual contribution (what truly moved the verdict), largest first
    hits.sort(key=lambda x: x["contribution"], reverse=True)
    return hits[:n]


def _find_highlight_spans(text: str, top_words: list[dict]) -> list[dict]:
    """
    Map each top term back to character spans in the original text.

    Terms are cleaned forms ("mainstream medium") and may be word pairs, so a
    plain text search can't find them in "mainstream media". Instead, re-run
    the same cleaning while keeping offsets, and match terms against
    consecutive cleaned tokens. A pair's span covers everything between its
    two words (e.g. stopwords that cleaning removed).

    Returns non-overlapping spans sorted by position. Where terms overlap,
    word pairs win over single words (the pair carries more context), then
    the larger contribution wins (top_words is already sorted by it).
    """
    tokens = clean_tokens_with_spans(text)
    lemmas = [t[0] for t in tokens]
    taken: list[tuple[int, int]] = []
    spans: list[dict] = []

    ordered = sorted(top_words, key=lambda w: -len(w["word"].split()))  # stable: keeps contribution order
    for w in ordered:
        parts = w["word"].split()
        k = len(parts)
        if k == 0:
            continue
        for i in range(len(lemmas) - k + 1):
            if lemmas[i:i + k] != parts:
                continue
            start, end = tokens[i][1], tokens[i + k - 1][2]
            if any(start < e and s < end for s, e in taken):
                continue
            taken.append((start, end))
            spans.append({"start": start, "end": end, "word": w["word"], "direction": w["direction"]})

    spans.sort(key=lambda x: x["start"])
    return spans


def _count_all_word_directions(input_tokens: set[str], vec) -> dict:
    """
    Count ALL article tokens by their direction (real vs fake),
    not just the top 10.  Used to show the user a full-article signal
    balance rather than a potentially misleading chip list.
    """
    if not _coef_map or not hasattr(_model, "coef_"):
        return {"real_word_count": 0, "fake_word_count": 0, "total_known_words": 0}

    vocab   = _tfidf.vocabulary_
    coefs   = _model.coef_[0]
    vec_arr = vec.toarray()[0]

    real_count = 0
    fake_count = 0

    for token in input_tokens:
        idx = vocab.get(token)
        if idx is None:
            continue
        if float(vec_arr[idx]) == 0.0:
            continue

        contribution = float(coefs[idx]) * float(vec_arr[idx])
        if contribution > 0:
            fake_count += 1
        elif contribution < 0:
            real_count += 1

    return {
        "real_word_count":  real_count,
        "fake_word_count":  fake_count,
        "total_known_words": real_count + fake_count,
    }


def _generate_reasoning(
    top_words: list[dict],
    verdict: str,
    net_real: float,
    net_fake: float,
) -> str:
    """
    Dynamically build a reasoning string from the actual top contributing words
    and their net contribution totals.  No hardcoded templates.
    """
    if not top_words:
        return (
            "No significant indicator words could be identified in this text. "
            "The model made its judgment based on overall vocabulary patterns."
        )

    # ── Part 1: name the top-3 words by contribution (already sorted desc) ────
    names = [w["word"] for w in top_words[:3]]
    if len(names) == 1:
        word_phrase = f"The word '{names[0]}'"
    elif len(names) == 2:
        word_phrase = f"The words '{names[0]}' and '{names[1]}'"
    else:
        word_phrase = f"The words '{names[0]}', '{names[1]}', and '{names[2]}'"
    part1 = f"{word_phrase} had the strongest influence on this result."

    # ── Part 2: net contribution scores, ordered by verdict ──────────────────
    if verdict == "Fake":
        part2 = (
            f"Combined fake-signal contribution: {net_fake:.3f} "
            f"vs real-signal contribution: {net_real:.3f}."
        )
    else:
        part2 = (
            f"Combined real-signal contribution: {net_real:.3f} "
            f"vs fake-signal contribution: {net_fake:.3f}."
        )

    # ── Part 3: one-sentence balance description ──────────────────────────────
    if net_fake > net_real and verdict == "Fake":
        part3 = (
            "Sensationalist or unverified language patterns dominated "
            "the article's vocabulary."
        )
    elif net_real > net_fake and verdict == "Real":
        part3 = (
            "Measured, attributed, and evidence-based language patterns dominated "
            "the article's vocabulary."
        )
    elif abs(net_real - net_fake) < 0.05:
        part3 = (
            "The article's language showed a near-equal mix of real-news and "
            "fake-news signals \u2014 treat this result with caution."
        )
    else:
        part3 = (
            "The model's verdict was driven by the overall balance of "
            "vocabulary patterns in the text."
        )

    return f"{part1} {part2} {part3}"
