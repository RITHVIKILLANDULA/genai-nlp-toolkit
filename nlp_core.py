"""Shared NLP primitives, standard library only.

Tokenization, sentence splitting, TF-IDF vectors, cosine similarity, and the
math helpers (sigmoid, dot product) the rest of the toolkit is built on. No
numpy, no third-party packages -- every loop here is plain Python so the
behaviour is fully transparent and deterministic.
"""
from __future__ import annotations

import math
import re
from collections import Counter

# A compact English stopword list. Kept inline so there is no data file to load.
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have", "he",
    "her", "him", "his", "how", "i", "if", "in", "into", "is", "it", "its",
    "just", "me", "my", "no", "not", "of", "on", "or", "our", "out", "over",
    "she", "so", "than", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "to", "up", "was", "we", "were", "what", "when",
    "which", "who", "why", "will", "with", "would", "you", "your", "s", "t",
}

_WORD_RE = re.compile(r"[a-z0-9']+")
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")


def tokenize(text: str, drop_stop: bool = True) -> list[str]:
    """Lowercase word tokens. Optionally strip stopwords and 1-char tokens."""
    toks = _WORD_RE.findall(text.lower())
    if drop_stop:
        toks = [t for t in toks if t not in STOPWORDS and len(t) > 1]
    return toks


def split_sentences(text: str) -> list[str]:
    """Split a paragraph into sentences on terminal punctuation."""
    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return []
    parts = _SENT_RE.split(text)
    return [p.strip() for p in parts if p.strip()]


def term_freq(tokens: list[str]) -> dict[str, float]:
    """Raw term counts normalised by document length (L1)."""
    n = len(tokens)
    if n == 0:
        return {}
    counts = Counter(tokens)
    return {w: c / n for w, c in counts.items()}


def inverse_doc_freq(docs_tokens: list[list[str]]) -> dict[str, float]:
    """Smoothed idf: ln((1 + N) / (1 + df)) + 1, over a list of token lists."""
    n_docs = len(docs_tokens)
    df: Counter = Counter()
    for toks in docs_tokens:
        for w in set(toks):
            df[w] += 1
    return {w: math.log((1 + n_docs) / (1 + d)) + 1.0 for w, d in df.items()}


def tfidf_vector(tokens: list[str], idf: dict[str, float]) -> dict[str, float]:
    """One L2-normalised tf-idf sparse vector for a token list."""
    tf = term_freq(tokens)
    vec = {w: f * idf.get(w, 0.0) for w, f in tf.items()}
    norm = math.sqrt(sum(v * v for v in vec.values()))
    if norm > 0:
        vec = {w: v / norm for w, v in vec.items()}
    return vec


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    """Cosine similarity of two sparse vectors (dicts)."""
    if not a or not b:
        return 0.0
    # iterate over the smaller dict
    if len(a) > len(b):
        a, b = b, a
    dot = sum(v * b.get(w, 0.0) for w, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def sigmoid(z: float) -> float:
    """Numerically stable logistic function."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)
