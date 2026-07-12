"""Lexicon-based sentiment scoring over a small built-in polarity lexicon.

Each token is looked up in a hand-built polarity table. I add two rule-based
touches that a bare bag-of-words misses: a preceding negation flips the next
polar word, and a small set of intensifiers scales it. The document score is
the mean polar-token contribution, squashed into [-1, 1].
"""
from __future__ import annotations

import re

# Compact polarity lexicon: word -> polarity in [-1, 1].
POSITIVE = {
    "good": 0.7, "great": 0.9, "excellent": 1.0, "amazing": 0.95, "love": 0.9,
    "loved": 0.9, "wonderful": 0.9, "best": 0.85, "happy": 0.8, "fantastic": 0.95,
    "brilliant": 0.9, "positive": 0.6, "success": 0.7, "successful": 0.75,
    "win": 0.7, "wins": 0.7, "gain": 0.6, "gains": 0.6, "strong": 0.6,
    "improve": 0.6, "improved": 0.65, "improvement": 0.65, "recommend": 0.7,
    "enjoy": 0.75, "enjoyed": 0.75, "beautiful": 0.8, "perfect": 0.95,
    "clear": 0.5, "helpful": 0.7, "reliable": 0.65, "smooth": 0.55, "fast": 0.5,
    "impressive": 0.8, "delight": 0.85, "delighted": 0.85, "solid": 0.55,
}
NEGATIVE = {
    "bad": -0.7, "terrible": -0.95, "awful": -0.95, "hate": -0.9, "hated": -0.9,
    "worst": -0.95, "poor": -0.65, "negative": -0.6, "fail": -0.75,
    "failed": -0.75, "failure": -0.8, "loss": -0.6, "losses": -0.6,
    "weak": -0.6, "broken": -0.7, "bug": -0.55, "buggy": -0.65, "slow": -0.55,
    "disappointed": -0.8, "disappointing": -0.8, "confusing": -0.6,
    "confused": -0.55, "crash": -0.7, "crashes": -0.7, "wrong": -0.6,
    "difficult": -0.5, "hard": -0.35, "annoying": -0.7, "useless": -0.85,
    "problem": -0.5, "problems": -0.5, "unreliable": -0.75, "expensive": -0.4,
    "ugly": -0.7, "waste": -0.8, "horrible": -0.9,
}
LEXICON = {**POSITIVE, **NEGATIVE}

NEGATIONS = {"not", "no", "never", "n't", "none", "cannot", "without", "hardly"}
INTENSIFIERS = {"very": 1.5, "really": 1.4, "so": 1.3, "extremely": 1.8,
                "incredibly": 1.7, "too": 1.2, "quite": 1.15, "totally": 1.4}

_WORD_RE = re.compile(r"[a-z']+")


def score_text(text: str) -> dict:
    """Score one document. Returns compound score, label, and hit detail."""
    words = _WORD_RE.findall(text.lower())
    contributions: list[tuple[str, float]] = []
    pos_hits = 0
    neg_hits = 0
    i = 0
    while i < len(words):
        w = words[i]
        if w in LEXICON:
            pol = LEXICON[w]
            # look back up to two tokens for negation / intensifier
            mult = 1.0
            negate = False
            for back in (1, 2):
                if i - back >= 0:
                    prev = words[i - back]
                    if prev in NEGATIONS:
                        negate = True
                    if prev in INTENSIFIERS:
                        mult *= INTENSIFIERS[prev]
            val = pol * mult
            if negate:
                val = -val * 0.9
            contributions.append((w, val))
            if val >= 0:
                pos_hits += 1
            else:
                neg_hits += 1
        i += 1

    if contributions:
        raw = sum(v for _, v in contributions) / len(contributions)
    else:
        raw = 0.0
    # squash to keep the compound in [-1, 1] even with intensifiers
    compound = max(-1.0, min(1.0, raw))
    label = "positive" if compound > 0.05 else "negative" if compound < -0.05 else "neutral"
    return {
        "compound": compound,
        "label": label,
        "pos_hits": pos_hits,
        "neg_hits": neg_hits,
        "contributions": contributions,
        "n_tokens": len(words),
    }
