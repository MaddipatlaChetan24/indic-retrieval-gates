"""FLARE with a threshold sweep (theta = look_ahead_filter_prob) in one pass; see threshold_sweep.py.
Queue: pass "baseline:flare_sweep", out_name "tune_flare". All other settings = flare.DEFAULTS."""
from __future__ import annotations

import math

from src.baselines import flare
from src.baselines.threshold_sweep import FLARE_GRID, sweep


def step1_score(lm, item):
    """Min token probability in the first look-ahead sentence (closed-book): step 1 fires iff this <= theta."""
    c = flare.DEFAULTS
    g = lm.generate(lm.prompt(item["question"], None, prefix=""), c["max_tokens"])
    sent, n, _ = flare._first_sentence(g, c["min_sent_len"])
    return min((math.exp(lp) for lp in g.logprobs[:n]), default=None) if sent else None


def run(item, model, tok, retriever, lm=None, grid=FLARE_GRID, **cfg) -> dict:
    return sweep(flare, "theta", grid, item, model, tok, retriever, lm=lm, step1_score=step1_score, **cfg)
