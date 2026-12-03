"""LLM-independent retrieval gate (after "LLM-Independent Adaptive RAG", arXiv 2505.04253):
question-side features only, no LM call, + logistic regression.

Features (subset of the original; see NOTES.md):
  - language (one-hot);
  - question type from the English version of the question (src.signals.question_type), so the
    type is defined identically across languages;
  - entity coverage in that language's Wikipedia, approximated with the fixed BM25 retriever:
    fraction of the question's content words found in the top-k passages / in their titles,
    top-1 BM25 score and top1-topk score gap (popularity/coverage proxies);
  - question length, contains a digit.

Usage (analyst):  X_tr = [features(it, hits[it_id]) ...]; m = fit(X_tr, y_tr); p = predict_proba(m, X_te)
where hits = retriever.search(question, k=5) (cache them: it is the same call the RAG pass makes).
"""
from __future__ import annotations

import re

import numpy as np

from src.baselines._text import is_real_word, strip_punct

_WORD = re.compile(r"\S+")


def content_words(text: str, lang: str) -> list[str]:
    return [strip_punct(w).lower() for w in _WORD.findall(text or "") if is_real_word(w, lang)]


def coverage_features(question: str, lang: str, hits: list[dict] | None) -> dict:
    words = set(content_words(question, lang))
    if hits is None:
        return {"cov_text": np.nan, "cov_title": np.nan, "bm25_top1": np.nan, "bm25_gap": np.nan}
    body = " ".join(f"{h.get('title', '')} {h.get('text', '')}" for h in hits).lower()
    titles = " ".join(h.get("title", "") or "" for h in hits).lower()
    scores = [float(h.get("score", np.nan)) for h in hits]
    return {
        "cov_text": float(np.mean([w in body for w in words])) if words else 0.0,
        "cov_title": float(np.mean([w in titles for w in words])) if words else 0.0,
        "bm25_top1": scores[0] if scores else 0.0,
        "bm25_gap": scores[0] - scores[-1] if scores else 0.0,
    }


def features(item: dict, hits: list[dict] | None = None) -> dict:
    from src.signals import question_type

    lang, q = item["lang"], item["question"]
    f = {f"lang={lang}": 1.0, f"qtype={question_type(item.get('question_en') or q)}": 1.0,
         "q_len": float(len(q.split())), "has_digit": float(bool(re.search(r"\d", q)))}
    f.update(coverage_features(q, lang, hits))
    return f


def fit(X: list[dict], y, seed: int = 13, C: float = 1.0):
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    m = make_pipeline(DictVectorizer(sparse=False), SimpleImputer(strategy="median", keep_empty_features=True),
                      StandardScaler(), LogisticRegression(C=C, max_iter=2000, random_state=seed))
    return m.fit(X, np.asarray(y).astype(int))


def predict_proba(model, X: list[dict]) -> np.ndarray:
    """p(retrieve-worthy label) — higher = retrieve; threshold with single_estimator / global_conformal."""
    return model.predict_proba(X)[:, 1]
