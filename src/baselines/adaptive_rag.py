"""Adaptive-RAG-style query-complexity classifier (Jeong et al., NAACL 2024), multilingual.

Original: T5-large fine-tuned to predict A (no retrieval) / B (single-step) / C (multi-step) from the
question alone; silver labels = the cheapest strategy that answers correctly, and questions no strategy
answers get the label of their dataset's inductive bias (single-hop datasets -> B).
Here (see NOTES.md): only A/B exist (closed-book vs single BM25 RAG, no multi-step strategy), so
  label = A if closed-book correct, else B   (B also for "both wrong": single-hop inductive bias);
classifier = frozen small multilingual encoder (default intfloat/multilingual-e5-small, CPU) +
logistic-regression head, trained on the pooled train split of all languages.

Usage (analyst):
    E_tr = embed(questions_train, cache="results/cache/e5_train.npy"); E_te = embed(questions_test, ...)
    clf = fit(E_tr, silver_labels(cb_ok_tr, rag_ok_tr)); p = predict_proba(clf, E_te)  # p(B) = retrieve
`embed` loads a ~118M-parameter sentence encoder on CPU (not an LLM, no GPU lock needed, but it is the
analyst/experiment-runner who calls it — baselines-engineer never runs models).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

DEFAULT_ENCODER = "intfloat/multilingual-e5-small"


def silver_labels(cb_correct, rag_correct) -> np.ndarray:
    """1 = B (retrieve), 0 = A (no retrieval). rag_correct is kept for the record: with no multi-step
    strategy, 'RAG right' and 'both wrong' both map to B."""
    cb = np.asarray(cb_correct).astype(bool)
    if len(cb) != len(np.asarray(rag_correct)):
        raise ValueError("cb_correct and rag_correct differ in length")
    return (~cb).astype(int)


def embed(texts: list[str], model_name: str = DEFAULT_ENCODER, cache: str | None = None,
          batch_size: int = 64) -> np.ndarray:
    if cache and Path(cache).exists():
        E = np.load(cache)
        if len(E) == len(texts):
            return E
    from sentence_transformers import SentenceTransformer

    enc = SentenceTransformer(model_name, device="cpu")
    prefix = "query: " if "e5" in model_name else ""
    E = enc.encode([prefix + (t or "") for t in texts], batch_size=batch_size, normalize_embeddings=True)
    E = np.asarray(E, dtype=np.float32)
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, E)
    return E


def fit(X, y, seed: int = 13, C: float = 1.0):
    from sklearn.linear_model import LogisticRegression

    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        raise ValueError("silver labels contain a single class; classifier undefined")
    return LogisticRegression(C=C, max_iter=2000, random_state=seed).fit(np.asarray(X), y)


def predict_proba(clf, X) -> np.ndarray:
    """p(B) = p(question needs retrieval); higher = retrieve."""
    return clf.predict_proba(np.asarray(X))[:, 1]


def predict_label(clf, X) -> np.ndarray:
    """Adaptive-RAG's own decision: argmax class (retrieve iff p(B) > 0.5)."""
    return predict_proba(clf, X) > 0.5
