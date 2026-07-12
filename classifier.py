"""Clickbait / low-trust headline classifier.

TF-IDF features over a vocabulary learned from the training split, fed into a
logistic regression I train with full-batch gradient descent and L2
regularisation. Everything is written out by hand: the vocabulary build, the
tf-idf projection into a dense feature vector, the gradient step, and the
evaluation metrics (accuracy, confusion matrix, ROC curve, AUC).
"""
from __future__ import annotations

import math

from nlp_core import inverse_doc_freq, sigmoid, term_freq, tokenize


class TfidfVectorizer:
    """Learns a vocabulary + idf from training docs, projects to dense rows."""

    def __init__(self, min_df: int = 2, max_features: int = 300):
        self.min_df = min_df
        self.max_features = max_features
        self.vocab: dict[str, int] = {}
        self.idf: dict[str, float] = {}

    def fit(self, docs: list[str]) -> "TfidfVectorizer":
        tokens = [tokenize(d) for d in docs]
        idf = inverse_doc_freq(tokens)
        # document frequency for the min_df cut
        df: dict[str, int] = {}
        for toks in tokens:
            for w in set(toks):
                df[w] = df.get(w, 0) + 1
        eligible = [w for w, c in df.items() if c >= self.min_df]
        # keep the most informative (highest idf) terms up to max_features
        eligible.sort(key=lambda w: idf[w], reverse=True)
        eligible = eligible[: self.max_features]
        eligible.sort()
        self.vocab = {w: i for i, w in enumerate(eligible)}
        self.idf = {w: idf[w] for w in eligible}
        return self

    def transform(self, docs: list[str]) -> list[list[float]]:
        rows = []
        for d in docs:
            tf = term_freq(tokenize(d))
            vec = [0.0] * len(self.vocab)
            norm = 0.0
            for w, f in tf.items():
                j = self.vocab.get(w)
                if j is not None:
                    val = f * self.idf[w]
                    vec[j] = val
                    norm += val * val
            norm = math.sqrt(norm)
            if norm > 0:
                vec = [v / norm for v in vec]
            rows.append(vec)
        return rows


class LogisticRegression:
    """Binary logistic regression via batch gradient descent with L2."""

    def __init__(self, lr: float = 0.5, epochs: int = 400, l2: float = 0.002):
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.w: list[float] = []
        self.b: float = 0.0
        self.loss_history: list[float] = []

    def fit(self, X: list[list[float]], y: list[int]) -> "LogisticRegression":
        n = len(X)
        d = len(X[0]) if X else 0
        self.w = [0.0] * d
        self.b = 0.0
        for _ in range(self.epochs):
            gw = [0.0] * d
            gb = 0.0
            loss = 0.0
            for xi, yi in zip(X, y):
                z = self.b + sum(self.w[j] * xi[j] for j in range(d))
                p = sigmoid(z)
                err = p - yi
                for j in range(d):
                    if xi[j] != 0.0:
                        gw[j] += err * xi[j]
                gb += err
                # clipped log loss for the history plot
                pc = min(max(p, 1e-12), 1 - 1e-12)
                loss += -(yi * math.log(pc) + (1 - yi) * math.log(1 - pc))
            for j in range(d):
                self.w[j] -= self.lr * (gw[j] / n + self.l2 * self.w[j])
            self.b -= self.lr * (gb / n)
            self.loss_history.append(loss / n)
        return self

    def predict_proba(self, X: list[list[float]]) -> list[float]:
        out = []
        for xi in X:
            z = self.b + sum(self.w[j] * xi[j] for j in range(len(self.w)))
            out.append(sigmoid(z))
        return out


def confusion_matrix(y_true: list[int], y_pred: list[int]) -> dict:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def accuracy(y_true: list[int], y_pred: list[int]) -> float:
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    return correct / len(y_true) if y_true else 0.0


def precision_recall_f1(cm: dict) -> tuple[float, float, float]:
    tp, fp, fn = cm["tp"], cm["fp"], cm["fn"]
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return prec, rec, f1


def roc_curve(y_true: list[int], scores: list[float], steps: int = 50) -> tuple[list[dict], float]:
    """ROC points sweeping the decision threshold, plus trapezoidal AUC."""
    pos = sum(1 for y in y_true if y == 1)
    neg = len(y_true) - pos
    points = [{"x": 0.0, "y": 0.0}]
    thresholds = [i / steps for i in range(steps, -1, -1)]
    for th in thresholds:
        tp = sum(1 for y, s in zip(y_true, scores) if y == 1 and s >= th)
        fp = sum(1 for y, s in zip(y_true, scores) if y == 0 and s >= th)
        tpr = tp / pos if pos else 0.0
        fpr = fp / neg if neg else 0.0
        points.append({"x": fpr, "y": tpr})
    # dedupe + sort by fpr for a clean monotone curve
    points = sorted({(round(p["x"], 6), round(p["y"], 6)) for p in points})
    points = [{"x": x, "y": y} for x, y in points]
    auc = 0.0
    for i in range(1, len(points)):
        dx = points[i]["x"] - points[i - 1]["x"]
        auc += dx * (points[i]["y"] + points[i - 1]["y"]) / 2
    return points, auc
