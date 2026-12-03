"""Conformal risk control (Angelopoulos et al., 2022) for the retrieve/no-retrieve threshold,
language-conditional (Mondrian): one threshold per language from that language's calibration rows.

Decision: retrieve(q) = 1[score(q) > tau].
Risk controlled (default "fnr"): the probability that retrieval would help but the gate does not retrieve,
   loss_i(tau) = 1[score_i <= tau] on rows with class == helps  (missed-gain rate among helps questions).
Alternative "miss": same loss on ALL rows (loss 0 for non-helps), i.e. P(helps and not retrieved).
Both losses are bounded by B=1 and non-decreasing in tau, so the CRC choice
   tau_hat = max{tau : n/(n+1) * R_hat(tau) + B/(n+1) <= alpha}
gives E[risk on a new exchangeable row of that language] <= alpha.
If no finite tau qualifies (too few calibration rows), tau = -inf (always retrieve; trivially safe).
"""
from __future__ import annotations

import numpy as np

RISKS = ("fnr", "miss")


def _loss_rows(scores, helps, risk):
    scores, helps = np.asarray(scores, float), np.asarray(helps).astype(bool)
    if risk == "fnr":
        return scores[helps], len(scores[helps])
    if risk == "miss":
        return scores[helps], len(scores)
    raise ValueError(risk)


def crc_threshold(scores, helps, alpha: float, risk: str = "fnr", B: float = 1.0) -> float:
    s_pos, n = _loss_rows(scores, helps, risk)
    if n == 0:
        return -np.inf
    s_pos = np.sort(s_pos)
    # candidate taus: -inf and each positive score; R_hat(tau)= #{s_pos <= tau}/n
    cands = np.concatenate([[-np.inf], s_pos])
    counts = np.searchsorted(s_pos, cands, side="right")
    ok = (n / (n + 1)) * (counts / n) + B / (n + 1) <= alpha
    if not ok[0]:
        return -np.inf
    # largest tau before the first violation (R_hat monotone, so ok is a prefix)
    last = np.argmin(ok) - 1 if not ok.all() else len(ok) - 1
    # cands[last] is the lower end of the admissible gap: retrieves no fewer rows than any admissible tau
    return float(cands[last])


def mondrian_thresholds(scores, helps, groups, alpha: float, risk: str = "fnr") -> dict:
    scores, helps, groups = np.asarray(scores, float), np.asarray(helps), np.asarray(groups)
    return {g: crc_threshold(scores[groups == g], helps[groups == g], alpha, risk) for g in np.unique(groups)}


def apply_thresholds(scores, groups, taus) -> np.ndarray:
    """taus: dict group->tau or a single float (global threshold)."""
    scores, groups = np.asarray(scores, float), np.asarray(groups)
    if not isinstance(taus, dict):
        return scores > taus
    t = np.array([taus.get(g, -np.inf) for g in groups], dtype=float)
    return scores > t


def realized_risk(retrieve, helps, risk: str = "fnr") -> float:
    retrieve, helps = np.asarray(retrieve, bool), np.asarray(helps).astype(bool)
    if risk == "fnr":
        return float((~retrieve[helps]).mean()) if helps.any() else np.nan
    return float((helps & ~retrieve).mean()) if len(helps) else np.nan
