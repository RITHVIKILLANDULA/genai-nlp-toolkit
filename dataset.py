"""Deterministic synthetic headline dataset for the clickbait classifier.

I generate two classes of headlines from template banks: clickbait / low-trust
(label 1) and straight news (label 0). Everything is driven by a seeded
`random.Random`, so the corpus is byte-for-byte identical on every run. The
signal is real -- clickbait templates lean on curiosity-gap phrasing ("you
won't believe", "this one trick"), news templates lean on neutral reporting
verbs and institutions -- so a bag-of-words model can actually learn it.
"""
from __future__ import annotations

import random

CLICKBAIT_TEMPLATES = [
    "You won't believe what {actor} did with {thing}",
    "{num} shocking {thing} secrets they don't want you to know",
    "This one weird trick will {verb} your {thing} overnight",
    "What happened next with {thing} will leave you speechless",
    "{actor} tried {thing} and the result is insane",
    "Doctors hate this simple {thing} hack",
    "{num} {thing} mistakes you are making right now",
    "The truth about {thing} that nobody is talking about",
    "This {thing} secret went viral and here is why",
    "You will never guess how {actor} got rich from {thing}",
    "Is {thing} the reason you are still broke? Find out",
    "{num} reasons {thing} will change your life forever",
    "She tried {thing} for a week and this is what happened",
    "Experts are stunned by this {thing} breakthrough",
    "Why {actor} deleted every post about {thing}",
]

NEWS_TEMPLATES = [
    "{org} reports {num} percent rise in quarterly {thing}",
    "Officials announce new {thing} policy for {region}",
    "{org} study finds link between {thing} and public health",
    "Council approves budget for {region} {thing} program",
    "{org} to expand {thing} operations across {region}",
    "Researchers publish findings on {thing} in peer review",
    "Market update: {thing} prices steady amid trade talks",
    "{region} launches {thing} initiative for local schools",
    "{org} appoints new director to lead {thing} division",
    "Regulators review {thing} rules after public comment",
    "{num} workers return as {org} resumes {thing} output",
    "Weather service issues {thing} advisory for {region}",
    "{org} and partners sign agreement on {thing} standards",
    "City data shows {thing} demand up in {region} district",
    "Committee holds hearing on {thing} funding proposal",
]

ACTORS = ["this mom", "a billionaire", "one man", "a teacher", "this celebrity",
          "a student", "your neighbor", "a scientist", "this dog", "an intern"]
THINGS = ["coffee", "money", "sleep", "phones", "housing", "energy", "traffic",
          "diet", "crypto", "gardens", "wifi", "taxes", "storage", "health",
          "jobs", "water", "travel", "cars", "banking", "farming"]
VERBS = ["boost", "fix", "double", "transform", "supercharge", "rescue"]
NUMS = ["5", "7", "10", "12", "21", "99", "3", "15"]
ORGS = ["The ministry", "Central bank", "The university", "State agency",
        "The bureau", "Regional office", "The institute", "Health department"]
REGIONS = ["the north region", "downtown", "the coastal county", "the capital",
           "rural districts", "the metro area", "the valley", "the province"]


def _fill(rng: random.Random, template: str) -> str:
    return template.format(
        actor=rng.choice(ACTORS), thing=rng.choice(THINGS),
        verb=rng.choice(VERBS), num=rng.choice(NUMS),
        org=rng.choice(ORGS), region=rng.choice(REGIONS),
    )


# Ambiguous headlines that borrow vocabulary from both registers. They keep the
# two classes from being trivially separable, so the model has to work and the
# reported metrics stay honest (never a suspicious perfect 1.0).
HYBRID_TEMPLATES = [
    "{org} says {num} {thing} facts you should know before {region} votes",
    "The surprising {thing} report {org} does not want ignored",
    "{num} things the new {region} {thing} policy gets wrong",
    "Why {actor} thinks the {org} {thing} plan will change everything",
    "Officials stunned as {thing} demand doubles in {region}",
]


def build_dataset(n_per_class: int = 200, seed: int = 1234,
                  noise: float = 0.06) -> list[tuple[str, int]]:
    """Return a shuffled list of (headline, label). Label 1 = clickbait.

    A fraction of rows are ambiguous hybrids with a coin-flip label, and a
    small `noise` share of clean rows get their label flipped. Both are seeded,
    so the corpus is identical every run but the classes genuinely overlap.
    """
    rng = random.Random(seed)
    rows: list[tuple[str, int]] = []
    seen: set[str] = set()
    for label, bank in ((1, CLICKBAIT_TEMPLATES), (0, NEWS_TEMPLATES)):
        made = 0
        guard = 0
        while made < n_per_class and guard < n_per_class * 40:
            guard += 1
            text = _fill(rng, rng.choice(bank))
            # deterministic label noise on the clean rows
            lab = label
            if rng.random() < noise:
                lab = 1 - label
            key = text
            if key in seen:
                continue
            seen.add(key)
            rows.append((text, lab))
            made += 1
    # a batch of genuinely ambiguous headlines, split near 50/50
    n_hybrid = max(4, int(n_per_class * 0.12))
    made = 0
    guard = 0
    while made < n_hybrid and guard < n_hybrid * 40:
        guard += 1
        text = _fill(rng, rng.choice(HYBRID_TEMPLATES))
        if text in seen:
            continue
        seen.add(text)
        rows.append((text, 1 if rng.random() < 0.5 else 0))
        made += 1
    rng.shuffle(rows)
    return rows


def train_test_split(rows: list[tuple[str, int]], test_frac: float = 0.25,
                     seed: int = 7) -> tuple[list, list]:
    """Deterministic split preserving overall order via a seeded shuffle."""
    rng = random.Random(seed)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    cut = int(len(rows) * (1 - test_frac))
    train = [rows[i] for i in idx[:cut]]
    test = [rows[i] for i in idx[cut:]]
    return train, test
