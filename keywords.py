"""TF-IDF keyword extraction over a corpus of documents.

Given several documents, I score every term in a target document by its
tf-idf weight and return the top terms. Because idf is computed across the
whole corpus, words that are common everywhere (even outside the stopword
list) get pushed down, and terms distinctive to one document rise.
"""
from __future__ import annotations

from nlp_core import inverse_doc_freq, term_freq, tokenize


def extract_keywords(docs: list[str], target_index: int = 0, top_k: int = 8) -> list[tuple[str, float]]:
    """Top-k (term, tfidf) pairs for one document within the corpus."""
    tokens = [tokenize(d) for d in docs]
    idf = inverse_doc_freq(tokens)
    tf = term_freq(tokens[target_index])
    scored = [(w, f * idf.get(w, 0.0)) for w, f in tf.items()]
    scored.sort(key=lambda kv: kv[1], reverse=True)
    return scored[:top_k]


def corpus_keywords(docs: list[str], top_k: int = 8) -> list[tuple[str, float]]:
    """Top-k terms across the whole corpus, ranked by summed tf-idf."""
    tokens = [tokenize(d) for d in docs]
    idf = inverse_doc_freq(tokens)
    agg: dict[str, float] = {}
    for toks in tokens:
        for w, f in term_freq(toks).items():
            agg[w] = agg.get(w, 0.0) + f * idf.get(w, 0.0)
    ranked = sorted(agg.items(), key=lambda kv: kv[1], reverse=True)
    return ranked[:top_k]
