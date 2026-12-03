"""Single-estimator retrieval gates (Moskvoretskii et al., 2025 style): retrieve iff score > tau.

Decision logic only; scores (mean/max entropy, perplexity, ...) come from src.signals, oriented so that
higher = more reason to retrieve. Threshold choices:
  - tune_threshold: maximise accuracy of the mixed policy on a tuning set (the paper's protocol:
    thresholds tuned on validation for best In-Accuracy);
  - english_tuned_threshold: the same, tuned on English rows only, then applied to every language (RQ2);
  - threshold_at_budget: retrieve on a fixed fraction of questions (for budget curves).
"""
from __future__ import annotations

import numpy as np

SIGNALS = ("mean_entropy", "max_entropy", "perplexity")


def decide(scores, tau) -> np.ndarray:
    return np.asarray(scores, float) > tau


def policy_correct(retrieve, cb_correct, rag_correct) -> np.ndarray:
    retrieve = np.asarray(retrieve, bool)
    return np.where(retrieve, np.asarray(rag_correct, float), np.asarray(cb_correct, float))


def candidate_thresholds(scores) -> np.ndarray:
    s = np.unique(np.asarray(scores, float)[~np.isnan(np.asarray(scores, float))])
    return np.concatenate([[-np.inf], s])  # -inf = always retrieve, max score = never retrieve


def tune_threshold(scores, cb_correct, rag_correct) -> float:
    """tau maximising mean policy accuracy; ties broken toward fewer retrievals (larger tau)."""
    scores = np.asarray(scores, float)
    best_tau, best_acc = -np.inf, -1.0
    for tau in candidate_thresholds(scores):
        acc = policy_correct(scores > tau, cb_correct, rag_correct).mean()
        if acc >= best_acc - 1e-12:
            best_tau, best_acc = tau, max(acc, best_acc)
    return float(best_tau)


def english_tuned_threshold(scores, cb_correct, rag_correct, langs, ref_lang: str = "en") -> float:
    m = np.asarray(langs) == ref_lang
    if not m.any():
        raise ValueError(f"no rows with lang={ref_lang!r}")
    return tune_threshold(np.asarray(scores, float)[m], np.asarray(cb_correct)[m], np.asarray(rag_correct)[m])


def threshold_at_budget(scores, budget: float) -> float:
    """tau such that the fraction of rows with score > tau is <= budget (as close as ties allow)."""
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    n_ret = int(np.floor(budget * n + 1e-9))
    if n_ret >= n:
        return -np.inf
    if n_ret <= 0:
        return float(s[-1])
    return float(s[n - n_ret - 1])
