"""Run the whole toolkit and render reports/index.html via dashkit.

Every number on the page comes from a live run of the engine here: the
classifier is trained, evaluated, and its ROC / confusion matrix computed;
sentiment is scored across the review set; keywords are ranked; and the article
is summarized. Nothing is hardcoded. `python3 dashboard.py` regenerates it.
"""
from __future__ import annotations

import os

import dashkit
import samples
from classifier import (
    LogisticRegression,
    TfidfVectorizer,
    accuracy,
    confusion_matrix,
    precision_recall_f1,
    roc_curve,
)
from dataset import build_dataset, train_test_split
from keywords import corpus_keywords
from sentiment import score_text
from summarizer import summarize

ACCENT = "#7c9cff"
PAL = ["#7c9cff", "#5eead4", "#fca5a5", "#fcd34d", "#c4b5fd", "#f9a8d4", "#93c5fd", "#86efac"]


def run_classifier():
    rows = build_dataset(n_per_class=200, seed=1234)
    train, test = train_test_split(rows, test_frac=0.25, seed=7)
    Xtr_docs = [t for t, _ in train]
    ytr = [y for _, y in train]
    Xte_docs = [t for t, _ in test]
    yte = [y for _, y in test]

    vec = TfidfVectorizer(min_df=2, max_features=300).fit(Xtr_docs)
    Xtr = vec.transform(Xtr_docs)
    Xte = vec.transform(Xte_docs)

    model = LogisticRegression(lr=0.5, epochs=400, l2=0.002).fit(Xtr, ytr)
    scores = model.predict_proba(Xte)
    preds = [1 if s >= 0.5 else 0 for s in scores]

    acc = accuracy(yte, preds)
    cm = confusion_matrix(yte, preds)
    prec, rec, f1 = precision_recall_f1(cm)
    roc_points, auc = roc_curve(yte, scores)

    return {
        "n_total": len(rows), "n_train": len(train), "n_test": len(test),
        "vocab": len(vec.vocab), "acc": acc, "cm": cm,
        "prec": prec, "rec": rec, "f1": f1,
        "roc": roc_points, "auc": auc,
        "loss": model.loss_history,
    }


def run_sentiment():
    results = []
    for doc_id, text in samples.REVIEWS:
        r = score_text(text)
        results.append((doc_id, text, r))
    return results


def build_page():
    clf = run_classifier()
    senti = run_sentiment()
    kw = corpus_keywords(samples.CORPUS, top_k=8)
    summ = summarize(samples.ARTICLE, k=3)

    # ---- KPIs -------------------------------------------------------------
    avg_compression = summ["compression"]
    docs_processed = len(senti) + len(samples.CORPUS) + 1  # reviews + corpus + article
    kpis = [
        {"label": "Tools", "value": "4", "count": 4, "sub": "summarize · sentiment · classify · keywords"},
        {"label": "Classifier accuracy", "value": f"{clf['acc']*100:.1f}%",
         "count": clf["acc"] * 100, "suf": "%", "dec": 1, "sub": f"{clf['n_test']} held-out headlines"},
        {"label": "ROC AUC", "value": f"{clf['auc']:.3f}",
         "count": clf["auc"], "dec": 3, "sub": "sweeping the decision threshold"},
        {"label": "Docs processed", "value": str(docs_processed),
         "count": docs_processed, "sub": "reviews + corpus + article"},
        {"label": "Avg compression", "value": f"{avg_compression*100:.0f}%",
         "count": avg_compression * 100, "suf": "%", "dec": 0, "sub": "summary chars / original"},
    ]

    # ---- Classifier section ----------------------------------------------
    cm = clf["cm"]
    conf_matrix = [
        [cm["tn"], cm["fp"]],  # actual news
        [cm["fn"], cm["tp"]],  # actual clickbait
    ]
    # loss curve, sampled to keep the line readable
    loss = clf["loss"]
    step = max(1, len(loss) // 40)
    loss_x = [str(i) for i in range(0, len(loss), step)]
    loss_y = [round(loss[i], 4) for i in range(0, len(loss), step)]

    classifier_section = {
        "title": "Clickbait classifier",
        "note": f"TF-IDF + logistic regression from scratch · {clf['vocab']} features · {clf['n_train']} train / {clf['n_test']} test",
        "cols": 2,
        "panels": [
            {"title": "ROC curve", "help": f"AUC {clf['auc']:.3f}",
             "chart": {"type": "roc", "points": clf["roc"], "auc": clf["auc"]}},
            {"title": "Confusion matrix", "help": "held-out test set",
             "chart": {"type": "heatmap",
                       "xLabels": ["pred news", "pred bait"],
                       "yLabels": ["news", "clickbait"],
                       "matrix": conf_matrix, "fmt": "int", "colorHi": "#7c9cff"}},
            {"title": "Training loss", "help": "batch gradient descent, log loss",
             "span": 2,
             "chart": {"type": "line", "x": loss_x,
                       "series": [{"name": "log loss", "color": PAL[1], "values": loss_y}],
                       "area": True, "yfmt": "2"}},
        ],
    }

    # ---- Metrics bars -----------------------------------------------------
    metrics_panel = {
        "title": "Precision / recall / F1", "help": "positive class = clickbait",
        "chart": {"type": "hbars", "vfmt": "pct", "items": [
            {"label": "Accuracy", "value": clf["acc"], "color": PAL[0]},
            {"label": "Precision", "value": clf["prec"], "color": PAL[4]},
            {"label": "Recall", "value": clf["rec"], "color": PAL[1]},
            {"label": "F1 score", "value": clf["f1"], "color": PAL[3]},
        ]},
    }

    # ---- Sentiment section ------------------------------------------------
    senti_x = [d for d, _, _ in senti]
    senti_vals = [round(r["compound"], 3) for _, _, r in senti]
    senti_colors = [PAL[1] if v >= 0 else PAL[2] for v in senti_vals]
    # bars chart uses one series; color per-bar is not supported, so split pos/neg
    pos_series = [v if v >= 0 else 0 for v in senti_vals]
    neg_series = [v if v < 0 else 0 for v in senti_vals]

    n_pos = sum(1 for _, _, r in senti if r["label"] == "positive")
    n_neg = sum(1 for _, _, r in senti if r["label"] == "negative")
    n_neu = len(senti) - n_pos - n_neg

    # one example gauge: pick the most positive review
    best = max(senti, key=lambda t: t[2]["compound"])
    gauge_val = best[2]["compound"]

    sentiment_section = {
        "title": "Sentiment across documents",
        "note": f"lexicon scorer with negation + intensifier rules · {len(senti)} reviews",
        "cols": 2,
        "panels": [
            {"title": "Compound score per review", "help": "green positive, red negative", "span": 2,
             "chart": {"type": "bars", "x": senti_x, "stacked": True, "yfmt": "2",
                       "series": [
                           {"name": "positive", "color": PAL[1], "values": pos_series},
                           {"name": "negative", "color": PAL[2], "values": neg_series},
                       ]}},
            {"title": "Label mix", "help": "how the 10 reviews split",
             "chart": {"type": "donut", "center": {"value": str(len(senti)), "label": "reviews"},
                       "items": [
                           {"label": "positive", "value": n_pos, "color": PAL[1]},
                           {"label": "negative", "value": n_neg, "color": PAL[2]},
                           {"label": "neutral", "value": n_neu, "color": PAL[6]},
                       ]}},
            {"title": f"Example gauge · {best[0]}", "help": best[1][:60] + "...",
             "chart": {"type": "gauge", "value": round(gauge_val, 2), "min": -1, "max": 1,
                       "label": "compound sentiment", "vfmt": "2",
                       "zones": [{"to": -0.05, "color": PAL[2]},
                                 {"to": 0.05, "color": PAL[6]},
                                 {"to": 1, "color": PAL[1]}]}},
        ],
    }

    # ---- Keywords + summary section --------------------------------------
    kw_items = [{"label": w, "value": round(v, 3), "color": PAL[i % len(PAL)]}
                for i, (w, v) in enumerate(kw)]

    summary_table = {
        "type": "table",
        "columns": ["metric", "value"],
        "accentCol": 1,
        "rows": [
            ["Original sentences", str(len(summ["sentences"]))],
            ["Selected sentences", str(len(summ["chosen"]))],
            ["Original chars", str(summ["orig_chars"])],
            ["Summary chars", str(summ["summary_chars"])],
            ["Compression", f"{summ['compression']*100:.0f}%"],
            ["Summary", summ["summary"]],
        ],
    }

    kw_section = {
        "title": "Keywords & summarization",
        "note": "corpus tf-idf keywords · TextRank extractive summary",
        "cols": 2,
        "panels": [
            {"title": "Top corpus keywords", "help": "summed tf-idf over 4 documents",
             "chart": {"type": "hbars", "vfmt": "2", "items": kw_items}},
            {"title": "Metrics overview", "help": "classifier held-out scores",
             "chart": metrics_panel["chart"]},
            {"title": "Summary: before / after", "help": "extractive, original order", "span": 2,
             "chart": summary_table},
        ],
    }

    out = os.path.join(os.path.dirname(__file__), "reports", "index.html")
    dashkit.render(
        out,
        title="GenAI & NLP Toolkit",
        subtitle=("Classic NLP built from scratch in pure Python: an extractive "
                  "TextRank summarizer, a lexicon sentiment scorer, a TF-IDF + "
                  "logistic-regression clickbait classifier, and TF-IDF keyword "
                  "extraction. Every panel is rendered from a live deterministic run."),
        accent=ACCENT,
        eyebrow="Live demo · NLP toolkit",
        kpis=kpis,
        sections=[classifier_section, sentiment_section, kw_section],
        footer="Standard library only · no numpy / sklearn · deterministic seed.",
        meta="genai-nlp-toolkit",
    )
    return out, clf, summ


def main():
    out, clf, summ = build_page()
    size = os.path.getsize(out)
    print(f"wrote {out} ({size} bytes)")
    print(f"classifier accuracy={clf['acc']:.4f} auc={clf['auc']:.4f} "
          f"vocab={clf['vocab']} test={clf['n_test']}")
    print(f"summary compression={summ['compression']*100:.1f}% "
          f"({summ['summary_chars']}/{summ['orig_chars']} chars)")


if __name__ == "__main__":
    main()
