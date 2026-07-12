"""Extractive summarizer using TextRank-style sentence centrality.

I build a similarity graph over the sentences of a document (cosine over
tf-idf vectors), then run power iteration of the PageRank recurrence to score
each sentence by how central it is. The top-scoring sentences, returned in
original order, are the summary. No sentence generation, purely extractive.
"""
from __future__ import annotations

from nlp_core import (
    cosine,
    inverse_doc_freq,
    split_sentences,
    tfidf_vector,
    tokenize,
)


def _pagerank(matrix: list[list[float]], damping: float = 0.85,
              iters: int = 60, tol: float = 1.0e-6) -> list[float]:
    """Power iteration over a row-normalised similarity matrix."""
    n = len(matrix)
    if n == 0:
        return []
    # column-normalise the transition weights
    col_sums = [sum(matrix[r][c] for r in range(n)) for c in range(n)]
    scores = [1.0 / n] * n
    for _ in range(iters):
        new = [(1.0 - damping) / n] * n
        for c in range(n):
            if col_sums[c] == 0:
                # dangling node: distribute evenly
                for r in range(n):
                    new[r] += damping * scores[c] / n
                continue
            for r in range(n):
                if matrix[r][c] != 0.0:
                    new[r] += damping * scores[c] * matrix[r][c] / col_sums[c]
        delta = sum(abs(new[i] - scores[i]) for i in range(n))
        scores = new
        if delta < tol:
            break
    return scores


def summarize(text: str, k: int = 3, sim_threshold: float = 0.06) -> dict:
    """Return the k most central sentences plus scoring detail.

    The result carries enough structure for both a CLI print and the dashboard:
    the ranked sentences, per-sentence centrality, and compression stats.
    """
    sentences = split_sentences(text)
    n = len(sentences)
    if n == 0:
        return {"summary": "", "sentences": [], "scores": [], "chosen": [],
                "orig_chars": 0, "summary_chars": 0, "compression": 0.0}

    tokens = [tokenize(s) for s in sentences]
    idf = inverse_doc_freq(tokens)
    vecs = [tfidf_vector(t, idf) for t in tokens]

    matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            sim = cosine(vecs[i], vecs[j])
            if sim >= sim_threshold:
                matrix[i][j] = sim
                matrix[j][i] = sim

    scores = _pagerank(matrix)
    k = max(1, min(k, n))
    order = sorted(range(n), key=lambda i: scores[i], reverse=True)
    chosen = sorted(order[:k])
    summary = " ".join(sentences[i] for i in chosen)

    orig_chars = sum(len(s) for s in sentences)
    summary_chars = len(summary)
    compression = summary_chars / orig_chars if orig_chars else 0.0
    return {
        "summary": summary,
        "sentences": sentences,
        "scores": scores,
        "chosen": chosen,
        "orig_chars": orig_chars,
        "summary_chars": summary_chars,
        "compression": compression,
    }
