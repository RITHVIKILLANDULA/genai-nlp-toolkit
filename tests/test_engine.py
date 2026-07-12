"""Real assertions over the engine: core math, classifier, sentiment, summary."""
from __future__ import annotations

import math

from classifier import (
    LogisticRegression,
    TfidfVectorizer,
    accuracy,
    confusion_matrix,
    roc_curve,
)
from dataset import build_dataset, train_test_split
from keywords import corpus_keywords
from nlp_core import cosine, sigmoid, split_sentences, tfidf_vector, tokenize
from sentiment import score_text
from summarizer import summarize


def check_sigmoid_bounds():
    assert abs(sigmoid(0) - 0.5) < 1e-9
    assert sigmoid(50) > 0.999 and sigmoid(-50) < 0.001
    # monotone
    assert sigmoid(1.0) > sigmoid(-1.0)


def check_cosine_identity_and_orthogonal():
    a = tfidf_vector(tokenize("machine learning models learn"), {"machine": 1, "learning": 1, "models": 1, "learn": 1})
    assert abs(cosine(a, a) - 1.0) < 1e-9
    b = tfidf_vector(tokenize("apples oranges bananas"), {"apples": 1, "oranges": 1, "bananas": 1})
    assert cosine(a, b) == 0.0


def check_tokenizer_drops_stopwords():
    toks = tokenize("The quick brown fox and the lazy dog")
    assert "the" not in toks and "and" not in toks
    assert "quick" in toks and "fox" in toks


def check_sentence_split_count():
    sents = split_sentences("First one. Second one! Third one? Done.")
    assert len(sents) == 4


def check_summarizer_is_extractive_and_shorter():
    text = ("Alpha beta gamma delta. The transit report shows ridership grew "
            "sharply this year. Ridership grew because of new service. "
            "Completely unrelated filler sentence about nothing at all. "
            "Officials praised the ridership growth and new service plans.")
    res = summarize(text, k=2)
    assert len(res["chosen"]) == 2
    # every summary sentence must be a verbatim source sentence (extractive)
    for i in res["chosen"]:
        assert res["sentences"][i] in res["summary"]
    assert res["summary_chars"] < res["orig_chars"]
    assert 0.0 < res["compression"] < 1.0


def check_sentiment_polarity_direction():
    pos = score_text("This is an excellent, wonderful, amazing product.")
    neg = score_text("This is a terrible, awful, horrible product.")
    assert pos["compound"] > 0.3 and pos["label"] == "positive"
    assert neg["compound"] < -0.3 and neg["label"] == "negative"


def check_sentiment_negation_flips():
    plain = score_text("The app is good.")
    negated = score_text("The app is not good.")
    assert plain["compound"] > 0
    assert negated["compound"] < plain["compound"]


def check_keywords_are_ranked_and_bounded():
    docs = [
        "solar wind renewable energy capacity grids",
        "interest rates inflation consumer spending bank",
        "machine learning translation embeddings languages",
    ]
    kw = corpus_keywords(docs, top_k=5)
    assert len(kw) == 5
    vals = [v for _, v in kw]
    assert vals == sorted(vals, reverse=True)  # descending
    assert all(v >= 0 for v in vals)


def check_dataset_deterministic_and_balanced():
    a = build_dataset(n_per_class=120, seed=1234)
    b = build_dataset(n_per_class=120, seed=1234)
    assert a == b  # fully deterministic
    labels = [y for _, y in a]
    frac_pos = sum(labels) / len(labels)
    # roughly balanced despite noise + hybrids
    assert 0.35 < frac_pos < 0.65


def check_classifier_learns_signal():
    rows = build_dataset(n_per_class=200, seed=1234)
    train, test = train_test_split(rows, test_frac=0.25, seed=7)
    vec = TfidfVectorizer(min_df=2, max_features=300).fit([t for t, _ in train])
    Xtr = vec.transform([t for t, _ in train])
    Xte = vec.transform([t for t, _ in test])
    model = LogisticRegression(lr=0.5, epochs=300, l2=0.002).fit(Xtr, [y for _, y in train])
    scores = model.predict_proba(Xte)
    preds = [1 if s >= 0.5 else 0 for s in scores]
    yte = [y for _, y in test]
    acc = accuracy(yte, preds)
    # well above chance, and below a suspicious perfect score
    assert 0.8 < acc < 1.0
    # loss should decrease over training
    assert model.loss_history[-1] < model.loss_history[0]


def check_roc_auc_valid_range():
    rows = build_dataset(n_per_class=200, seed=1234)
    train, test = train_test_split(rows, test_frac=0.25, seed=7)
    vec = TfidfVectorizer(min_df=2, max_features=300).fit([t for t, _ in train])
    Xtr = vec.transform([t for t, _ in train])
    Xte = vec.transform([t for t, _ in test])
    model = LogisticRegression(lr=0.5, epochs=200, l2=0.002).fit(Xtr, [y for _, y in train])
    scores = model.predict_proba(Xte)
    yte = [y for _, y in test]
    pts, auc = roc_curve(yte, scores)
    assert 0.5 < auc <= 1.0
    # ROC endpoints anchored at (0,0) and (1,1)
    assert pts[0]["x"] == 0.0
    assert abs(pts[-1]["x"] - 1.0) < 1e-9


def check_confusion_matrix_sums_to_n():
    y_true = [1, 0, 1, 0, 1, 1, 0, 0]
    y_pred = [1, 0, 0, 0, 1, 1, 1, 0]
    cm = confusion_matrix(y_true, y_pred)
    assert cm["tp"] + cm["tn"] + cm["fp"] + cm["fn"] == len(y_true)
    assert cm["tp"] == 3 and cm["tn"] == 3 and cm["fp"] == 1 and cm["fn"] == 1
