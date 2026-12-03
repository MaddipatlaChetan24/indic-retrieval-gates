"""Hidden-state probe: logistic regression on one middle-layer last-token hidden state.

Trained on ENGLISH TRAIN rows only and applied zero-shot to every language (RQ1).
English train rows get out-of-fold scores so the probe score can be used as a gate feature without leakage.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROBE_TRAIN_LANG = "en"
CS = np.logspace(-4, 1, 8)


@dataclass
class Probe:
    model: object
    trained_langs: set = field(default_factory=set)
    n_train: int = 0

    def predict(self, H: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(np.asarray(H, dtype=np.float32))[:, 1]


def _make(seed: int, min_class: int):
    """L2 logistic probe; C chosen by inner 3-fold CV when each class has >= 6 rows, else fixed strong L2."""
    if min_class >= 6:
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        clf = LogisticRegressionCV(Cs=CS, cv=cv, max_iter=3000, scoring="roc_auc")
    else:
        clf = LogisticRegression(C=0.01, max_iter=3000)
    return make_pipeline(StandardScaler(), clf)


def _min_class(y) -> int:
    return int(np.bincount(np.asarray(y).astype(int), minlength=2).min())


def train_mask(langs: np.ndarray, splits: np.ndarray) -> np.ndarray:
    return (np.asarray(langs) == PROBE_TRAIN_LANG) & (np.asarray(splits) == "train")


def train_probe(H, y, langs, splits, seed: int = 13) -> Probe | None:
    """Fit on rows with lang == 'en' and split == 'train' ONLY. Returns None if not trainable."""
    m = train_mask(langs, splits)
    y = np.asarray(y)
    if m.sum() < 10 or _min_class(y[m]) < 2:
        return None
    Ht, yt = np.asarray(H, dtype=np.float32)[m], y[m]
    model = _make(seed, _min_class(yt)).fit(Ht, yt)
    p = Probe(model, set(np.unique(np.asarray(langs)[m])), int(m.sum()))
    assert p.trained_langs == {PROBE_TRAIN_LANG}
    return p


def probe_scores(H, y, langs, splits, seed: int = 13) -> np.ndarray:
    """Score for every row: out-of-fold for English train rows, zero-shot English probe elsewhere."""
    H = np.asarray(H, dtype=np.float32)
    out = np.full(len(H), np.nan)
    probe = train_probe(H, y, langs, splits, seed)
    if probe is None:
        return out
    m = train_mask(langs, splits)
    out[~m] = probe.predict(H[~m])
    yt = np.asarray(y)[m]
    k = min(5, _min_class(yt))
    cv = StratifiedKFold(n_splits=max(2, k), shuffle=True, random_state=seed)
    inner = _make(seed, _min_class(yt) * (k - 1) // k)
    out[m] = cross_val_predict(inner, H[m], yt, cv=cv, method="predict_proba")[:, 1]
    return out


def inlang_probe_scores(H, y, seed: int = 13) -> np.ndarray:
    """Reference only: cross-validated probe trained within one language (in-language ceiling for RQ1)."""
    H, y = np.asarray(H, dtype=np.float32), np.asarray(y)
    if _min_class(y) < 2:
        return np.full(len(H), np.nan)
    k = min(5, _min_class(y))
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    return cross_val_predict(_make(seed, _min_class(y) * (k - 1) // k), H, y, cv=cv, method="predict_proba")[:, 1]
