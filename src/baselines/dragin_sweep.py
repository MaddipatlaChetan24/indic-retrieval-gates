"""DRAGIN with a threshold sweep (hallucination_threshold) in one pass; see threshold_sweep.py.
Queue: pass "baseline:dragin_sweep", out_name "tune_dragin". All other settings = dragin.DEFAULTS."""
from __future__ import annotations

import numpy as np

from src.baselines import dragin
from src.baselines._text import sentence_spans, word_span
from src.baselines.threshold_sweep import DRAGIN_GRID, sweep


def rind_max(gen, attn):
    """Max RIND value over all sentences of one generation (same formula as dragin.detect):
    step 1 fires iff this > threshold (real-word filtering only changes WHICH words are hits)."""
    text, spans = gen.text, gen.spans
    groups, words = dragin._words(text, spans)
    tok_att = attn.max(axis=1).mean(axis=0)
    ent = np.asarray(gen.entropy, dtype=float)
    w_att = np.array([tok_att[w].sum() for w in groups])
    w_ent = np.array([ent[w].mean() for w in groups])
    starts = []
    for w in groups:
        s, e = word_span(spans, w)
        starts.append(s + len(text[s:e]) - len(text[s:e].lstrip()))
    best = None
    for ss, se in sentence_spans(text):
        idx = [i for i, st in enumerate(starts) if ss <= st < se and words[i]]
        if not idx:
            continue
        a = w_att[idx]
        a = a / a.sum() if a.sum() > 0 else np.full(len(idx), 1.0 / len(idx))
        v = float((a * w_ent[idx] * len(idx)).max())
        best = v if best is None else max(best, v)
    return best


def step1_score(lm, item):
    g = lm.generate(lm.prompt(item["question"], None, prefix=""), dragin.DEFAULTS["max_tokens"])
    if not g.text.strip():
        return None
    return rind_max(g, lm.attention(g.ids))


def run(item, model, tok, retriever, lm=None, grid=DRAGIN_GRID, **cfg) -> dict:
    return sweep(dragin, "threshold", grid, item, model, tok, retriever, lm=lm, step1_score=step1_score, **cfg)
