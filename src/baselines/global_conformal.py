"""BalanceRAG-style GLOBAL (language-blind) risk-controlled retrieval threshold.

Same score, decision rule (retrieve iff score > tau) and risk as LAG's per-language thresholds in
src.conformal, but ONE threshold calibrated on the pooled calibration rows of all languages. This is the
comparison that isolates what per-language (Mondrian) calibration adds.

Two calibrators:
  - "crc": conformal risk control, marginal guarantee E[risk] <= alpha (delegates to
           src.conformal.crc_threshold so global and per-language use literally the same procedure);
  - "ltt": Learn-then-Test high-probability guarantee P(risk <= alpha) >= 1 - delta, binomial-tail
           p-values + fixed-sequence testing from tau=-inf upwards (closer to BalanceRAG, which certifies
           thresholds by sequential testing). Single gate, no abstention branch (see NOTES.md).
Risk ("fnr" default): fraction of helps-questions the gate does not retrieve for; "miss": fraction of
all rows that are helps and not retrieved (same definitions as src.conformal).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import binom


def _losses(scores, helps, risk):
    scores, helps = np.asarray(scores, float), np.asarray(helps).astype(bool)
    if risk == "fnr":
        return np.sort(scores[helps]), int(helps.sum())
    if risk == "miss":
        return np.sort(scores[helps]), len(scores)
    raise ValueError(risk)


def ltt_threshold(scores, helps, alpha: float, delta: float = 0.1, risk: str = "fnr") -> float:
    s_pos, n = _losses(scores, helps, risk)
    if n == 0:
        return -np.inf
    tau = -np.inf
    for cand in s_pos:  # loss count is non-decreasing in tau: test in order, stop at first non-rejection
        k = int(np.searchsorted(s_pos, cand, side="right"))
        p = binom.cdf(k, n, alpha)  # H0: risk(tau) > alpha
        if p > delta:
            break
        tau = float(cand)
    return tau


def global_threshold(scores, helps, alpha: float, method: str = "crc", delta: float = 0.1,
                     risk: str = "fnr") -> float:
    """Fit on the POOLED calibration rows (all languages). Apply with decide()."""
    if method == "crc":
        from src.conformal import crc_threshold

        return crc_threshold(scores, helps, alpha, risk=risk)
    if method == "ltt":
        return ltt_threshold(scores, helps, alpha, delta, risk)
    raise ValueError(method)


def decide(scores, tau: float) -> np.ndarray:
    return np.asarray(scores, float) > tau


def per_language_risk(retrieve, helps, langs, risk: str = "fnr") -> dict:
    """Realised risk of a global threshold in each language (where the guarantee can break)."""
    retrieve, helps, langs = np.asarray(retrieve, bool), np.asarray(helps).astype(bool), np.asarray(langs)
    out = {}
    for g in np.unique(langs):
        m = langs == g
        r, h = retrieve[m], helps[m]
        if risk == "fnr":
            out[str(g)] = float((~r[h]).mean()) if h.any() else float("nan")
        else:
            out[str(g)] = float((h & ~r).mean())
    return out
