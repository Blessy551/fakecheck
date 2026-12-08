"""
preprocessor.py
Text cleaning pipeline for FakeCheck.
Combines title + body, lowercases, removes punctuation, strips stopwords, lemmatizes.

NLTK data is bundled in the repo at backend/nltk_data/ so no network call is needed.
"""

import os
import re
from pathlib import Path

import nltk

# ── NLTK data path (bundled in repo for Vercel, fallback to home dir) ─────────
_BUNDLED_NLTK = Path(__file__).resolve().parents[2] / "nltk_data"
if _BUNDLED_NLTK.exists():
    nltk.data.path.insert(0, str(_BUNDLED_NLTK))

# Only download if the bundled data is missing (local dev convenience)
for _pkg in ("stopwords", "wordnet", "omw-1.4"):
    try:
        nltk.data.find(f"corpora/{_pkg}" if _pkg != "omw-1.4" else f"corpora/{_pkg}")
    except LookupError:
        try:
            nltk.download(_pkg, quiet=True, download_dir=str(_BUNDLED_NLTK))
        except Exception:
            pass

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

_lemmatizer = WordNetLemmatizer()
_stop_words = set(stopwords.words("english"))


def clean_text(text: str) -> str:
    """
    Clean a raw news article string.

    Steps:
        1. Lowercase
        2. Remove punctuation and special characters
        3. Tokenize by whitespace
        4. Remove English stopwords
        5. Lemmatize each token

    Args:
        text: Raw article string (may already be title + body combined).

    Returns:
        A single cleaned string ready for TF-IDF vectorization.
    """
    if not isinstance(text, str):
        text = str(text)

    # 1. Lowercase
    text = text.lower()

    # 2. Remove punctuation / special characters — keep only a-z and spaces
    text = re.sub(r"[^a-z\s]", " ", text)

    # 3. Tokenize
    tokens = text.split()

    # 4 & 5. Remove stopwords + lemmatize
    tokens = [
        _lemmatizer.lemmatize(tok)
        for tok in tokens
        if tok not in _stop_words and len(tok) > 1
    ]

    return " ".join(tokens)


def clean_tokens_with_spans(text: str) -> list[tuple[str, int, int]]:
    """
    Same cleaning as clean_text(), but keeps where each surviving token sits in
    the ORIGINAL text, so the UI can highlight model terms (which are lemmatised
    and may be word pairs) in the article the user actually submitted.

    Returns a list of (lemma, start, end) character offsets into `text`.
    """
    if not isinstance(text, str):
        text = str(text)

    # Lowercase char by char so offsets stay aligned with the original text
    lowered = "".join(c.lower() if len(c.lower()) == 1 else " " for c in text)

    spans = []
    for m in re.finditer(r"[a-z]+", lowered):
        tok = m.group()
        if tok in _stop_words or len(tok) <= 1:
            continue
        spans.append((_lemmatizer.lemmatize(tok), m.start(), m.end()))
    return spans
