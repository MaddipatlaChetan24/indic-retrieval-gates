"""LAG gate: logistic regression on cheap signals (gradient-boosted trees as a robustness check)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.signals import ENTITY_COLS, QTYPES

FAMILIES = {
    "logit": ["mean_entropy", "max_entropy", "perplexity"],
    "probe": ["probe_en"],
    "xling": ["xling_disagree"],
    # BM25 retrieval features (top-1 score, top1-top5 gap, question-word coverage of the top-5 passages):
    # need the BM25 search for every question (no LM call)
    "bm25": list(ENTITY_COLS),
    # question-only features: computed from the question text alone
    "question": ["q_len"] + [f"qtype_{t}" for t in QTYPES],
}
# extra cost of each family on top of the closed-book generation (DECISIONS.md #11)
FAMILY_COST = {
    "logit": "free (closed-book logprobs)",
    "probe": "free (closed-book hidden state)",
    "xling": "+1 LM call (answer to the English translation of the question; + MT of the question)",
    "bm25": "+1 BM25 search for every question (no LM call; passages reused if the gate retrieves)",
    "question": "free (question text only)",
}


def feature_columns(df: pd.DataFrame, families=tuple(FAMILIES), extra: list[str] = ()) -> list[str]:
    """Columns of the requested families that exist and are not entirely missing in df."""
    cols = [c for f in families for c in FAMILIES[f]] + list(extra)
    return [c for c in cols if c in df.columns and df[c].notna().any()]


class _Constant:
    def __init__(self, p: float):
        self.p = p

    def predict_proba(self, X):
        return np.column_stack([np.full(len(X), 1 - self.p), np.full(len(X), self.p)])


def make_model(kind: str = "lr", seed: int = 13):
    if kind == "lr":
        clf = LogisticRegression(C=1.0, max_iter=3000)
    elif kind == "gbt":
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                             min_samples_leaf=10, random_state=seed)
    else:
        raise ValueError(kind)
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), clf)


class Gate:
    def __init__(self, cols: list[str], kind: str = "lr", seed: int = 13):
        self.cols, self.kind, self.seed = list(cols), kind, seed
        self.model = None

    def fit(self, df: pd.DataFrame, y) -> "Gate":
        y = np.asarray(y).astype(int)
        if not self.cols or len(np.unique(y)) < 2:
            self.model = _Constant(float(y.mean()) if len(y) else 0.5)
        else:
            self.model = make_model(self.kind, self.seed).fit(df[self.cols].to_numpy(float), y)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.cols].to_numpy(float) if self.cols else np.zeros((len(df), 0))
        return self.model.predict_proba(X)[:, 1]
