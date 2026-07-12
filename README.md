# GenAI & NLP Toolkit

I built a set of classic NLP utilities in pure Python, with no machine-learning
libraries underneath. To be clear up front: this is TF-IDF, TextRank, and
logistic regression, not transformer models. There is no neural network and no
pretrained embedding. I wrote the math myself so every step is inspectable, and
the whole thing runs on the standard library.

There are four tools:

1. **Extractive summarizer.** I split a document into sentences, build a cosine
   similarity graph over their TF-IDF vectors, and run PageRank power iteration
   to score each sentence by centrality. The top sentences, kept in their
   original order, are the summary. It selects existing sentences rather than
   generating new text.
2. **Lexicon sentiment scorer.** Each token is looked up in a small hand-built
   polarity table. A preceding negation flips the next polar word and a short
   list of intensifiers scales it, so "not good" and "very good" land where you
   would expect. The document score is the mean polar contribution, squashed
   into [-1, 1].
3. **Clickbait / low-trust headline classifier.** I generate a deterministic
   synthetic set of headlines from two template banks, extract TF-IDF features
   over a vocabulary learned from the training split, and train a logistic
   regression with batch gradient descent and L2 regularisation. I report
   accuracy, a confusion matrix, and an ROC curve with trapezoidal AUC.
4. **TF-IDF keyword extraction.** Given a corpus, I rank terms in a document by
   their TF-IDF weight so words distinctive to that document rise above ones
   that are common everywhere.

## Run it

```bash
make demo       # builds the interactive Text Lab -> reports/index.html
make analytics  # builds the static analytics dashboard -> reports/index.html
make test       # runs the stdlib test suite (no pytest)
```

`make demo` runs `python3 interactive.py`. This is the live demo I point people
at: it trains the clickbait classifier once in Python, exports the learned
vocabulary, idf, and coefficients to inline JSON, and then re-implements the
summarizer, sentiment lexicon, TF-IDF keyword ranking, and the logistic scorer
in vanilla JavaScript. You edit a text box and all four models recompute on
every keystroke — no server, no libraries, and the JS output is verified to
match the Python engine exactly. `make analytics` keeps the original static
dashboard (`python3 dashboard.py`), which on my run prints:

```
classifier accuracy=0.9340 auc=0.9596 vocab=196 test=106
summary compression=32.5% (238/732 chars)
```

The classifier does not score a perfect 1.0, and that is on purpose. The
synthetic templates alone are almost trivially separable, so I inject a small
share of label noise and a batch of deliberately ambiguous "hybrid" headlines
that borrow vocabulary from both classes. The result is a genuine decision
boundary with irreducible error, which gives an ROC curve that actually curves
instead of snapping to the corner.

## How it works

- `nlp_core.py` -- tokenization, sentence splitting, TF-IDF vectors, cosine
  similarity, and a numerically stable sigmoid. Everything else builds on this.
- `summarizer.py` -- the similarity graph and PageRank power iteration.
- `sentiment.py` -- the polarity lexicon plus the negation and intensifier
  rules.
- `classifier.py` -- the TF-IDF vectorizer, the logistic regression trained by
  gradient descent, and the metrics (confusion matrix, precision/recall/F1,
  ROC/AUC).
- `dataset.py` -- the seeded synthetic headline generator and the train/test
  split.
- `keywords.py` -- document and corpus-level TF-IDF keyword ranking.
- `dashboard.py` -- runs all four tools on the sample inputs in `samples.py`
  and renders the static report through `dashkit.py`. Every KPI and chart on the
  page comes from a live run; nothing is hardcoded.
- `interactive.py` -- the live Text Lab. Trains the classifier, exports the
  model plus the lexicon and stopwords to inline JSON, and ships a self-contained
  page whose JavaScript re-implements the engine math and scores your input in
  real time.

Determinism is enforced everywhere randomness appears: the dataset generator
and the split both take fixed seeds, so the same run produces the same numbers
and the same dashboard.

## Layout

```
nlp_core.py       shared primitives (TF-IDF, cosine, sigmoid, tokenizer)
summarizer.py     TextRank extractive summarizer
sentiment.py      lexicon sentiment scorer with negation + intensifiers
classifier.py     TF-IDF + logistic regression, plus metrics
dataset.py        deterministic synthetic headline dataset
keywords.py       TF-IDF keyword extraction
samples.py        fixed sample inputs
dashboard.py      runs the engine, renders reports/index.html
dashkit.py        shared visualization kit (self-contained HTML)
tests/            stdlib test runner + engine assertions
Makefile          demo + test targets
```

## The dashboard

The generated page has a KPI row (tools, classifier accuracy, ROC AUC, docs
processed, average compression) and panels for the ROC curve, the confusion
matrix, the training-loss curve, per-review sentiment, the label mix, a single
example sentiment gauge, the top corpus keywords, and a before/after summary
table. It is one self-contained HTML file with no network calls.

*A from-scratch tour of classic NLP: summarize, score sentiment, classify, and extract keywords, with every number computed live and nothing pretrained.*
