"""Statistics: AUC, ECE, bootstrap CIs, paired bootstrap, McNemar."""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

N_BOOT = 1000
SEED = 13


def auc(y, s) -> float:
    y, s = np.asarray(y, float), np.asarray(s, float)
    m = ~(np.isnan(y) | np.isnan(s))
    y, s = y[m], s[m]
    if len(np.unique(y)) < 2:
        return np.nan
    return float(roc_auc_score(y, s))


def ece(y, p, bins: int = 10) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    if not len(y):
        return np.nan
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def bootstrap_ci(stat, *arrays, n_boot: int = N_BOOT, seed: int = SEED, level: float = 0.95):
    """Percentile CI of stat(*arrays[idx]) over row resamples. Returns (point, lo, hi)."""
    arrays = [np.asarray(a) for a in arrays]
    n = len(arrays[0])
    point = stat(*arrays)
    if n < 2:
        return point, np.nan, np.nan
    rng = np.random.default_rng(seed)
    vals = np.array([stat(*[a[idx] for a in arrays]) for idx in rng.integers(0, n, (n_boot, n))], dtype=float)
    vals = vals[~np.isnan(vals)]
    if not len(vals):
        return point, np.nan, np.nan
    q = (1 - level) / 2
    return point, float(np.quantile(vals, q)), float(np.quantile(vals, 1 - q))


def paired_bootstrap(a, b, n_boot: int = N_BOOT, seed: int = SEED):
    """Mean difference a-b on paired per-row values, 95% CI and two-sided bootstrap p-value."""
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    if n < 2:
        return dict(diff=float(d.mean()) if n else np.nan, lo=np.nan, hi=np.nan, p=np.nan)
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, n, (n_boot, n))].mean(1)
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    return dict(diff=float(d.mean()), lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)), p=float(p))


def mcnemar(a, b):
    """Exact McNemar on paired binary correctness. Returns b01 (a wrong, b right), b10, p."""
    a, b = np.asarray(a).astype(bool), np.asarray(b).astype(bool)
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    return dict(a_only=n10, b_only=n01, p=float(p))


def cohen_kappa(a, b) -> float:
    a, b = np.asarray(a).astype(int), np.asarray(b).astype(int)
    if not len(a):
        return np.nan
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else np.nan
