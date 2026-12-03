"""Attach every retrieval score (single signals, probes, gates, ablations, offline baselines) to the frame.

Score columns are named `score__<method>`; higher = retrieve. Training uses only `split == train` rows
(English train rows only for every `en`-trained model).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src.gate import FAMILIES, Gate, feature_columns
from src.probe import inlang_probe_scores, probe_scores
from src.signals import SIGNAL_ORIENTATION

SINGLE = ["max_entropy", "mean_entropy", "perplexity", "probe_en", "xling_disagree"]
REFERENCE = ["probe_inlang", "lex_inconsistency", "eigval_laplacian"]
LABELS = {
    "max_entropy": "Max entropy", "mean_entropy": "Mean entropy", "perplexity": "Perplexity",
    "probe_en": "Probe (en-trained)", "probe_inlang": "Probe (in-language, ref.)",
    "xling_disagree": "Cross-lingual disagreement (1 − xling_sim)",
    "lex_inconsistency": "Lexical inconsistency (5 samples, ref.)", "eigval_laplacian": "EigValLaplacian (5 samples, ref.)",
    "gate_en": "LAG gate, en-trained", "gate_lang": "LAG gate, per-language", "gate_pooled": "LAG gate, pooled",
    "gate_en_gbt": "GBT gate, en-trained", "gate_lang_gbt": "GBT gate, per-language",
    "gate_en_cbw": "en gate, target=closed-book wrong", "gate_lang_cbw": "per-lang gate, target=closed-book wrong",
    "twopart_lang": "Two-part gate p(cb wrong)·p(RAG right) (exploratory)",
    "twopart_lang_top5": "Two-part gate p(cb wrong)·p(answer in top-5) (exploratory)",
    "oracle": "Oracle", "random": "Random",
}


def label(m: str) -> str:
    if m in LABELS:
        return LABELS[m]
    for pre, txt in (("gate_en_no_", "en gate − "), ("gate_lang_no_", "per-lang gate − "), ("base_", "baseline: ")):
        if m.startswith(pre):
            return txt + m[len(pre):]
    return m


def _stack_hidden(df: pd.DataFrame, hidden: dict):
    langs = [l for l in df["lang"].unique() if l in hidden]
    if not langs:
        return None, None
    dims = {hidden[l].shape[1] for l in langs}
    if len(dims) > 1:
        warnings.warn(f"hidden dims differ across languages {dims}; probe skipped")
        return None, None
    idx = np.concatenate([np.flatnonzero(df["lang"].to_numpy() == l) for l in langs])
    H = np.concatenate([hidden[l] for l in langs])
    return idx, H


def add_probe(df: pd.DataFrame, hidden: dict, seed: int = 13) -> pd.DataFrame:
    idx, H = _stack_hidden(df, hidden)
    if idx is None or "helps" not in df:
        return df
    for target, col in (("helps", "probe_en"), ("cb_wrong", "probe_en_cbw")):
        y = df[target].to_numpy()[idx]
        ok = ~np.isnan(y)
        out = np.full(len(df), np.nan)
        out[idx[ok]] = probe_scores(H[ok], y[ok].astype(int), df["lang"].to_numpy()[idx][ok],
                                    df["split"].to_numpy()[idx][ok], seed)
        df[col] = out
    inl = np.full(len(df), np.nan)
    for l in df["lang"].unique():
        if l not in hidden:
            continue
        rows = np.flatnonzero(df["lang"].to_numpy() == l)
        y = df["helps"].to_numpy()[rows]
        ok = ~np.isnan(y)
        if ok.sum() >= 10:
            inl[rows[ok]] = inlang_probe_scores(hidden[l][ok], y[ok].astype(int), seed)
    df["probe_inlang"] = inl
    return df


def _fit_predict(df, train_mask, apply_mask, cols, target, kind, seed):
    tr = df[train_mask & df[target].notna()]
    out = np.full(len(df), np.nan)
    if len(tr) < 10:
        return out
    g = Gate(cols, kind, seed).fit(tr, tr[target].to_numpy())
    out[apply_mask] = g.predict(df[apply_mask])
    return out


def add_gates(df: pd.DataFrame, seed: int = 13, ablations: bool = True) -> tuple[pd.DataFrame, dict]:
    """Returns df with score__* columns and {method: n_train} info."""
    info = {}
    if "helps" not in df:
        return df, info
    train = df["split"].eq("train")
    en = df["lang"].eq("en")
    all_rows = np.ones(len(df), bool)
    fams = [f for f in FAMILIES if feature_columns(df, [f])]
    cols = feature_columns(df, fams)
    # DECISIONS.md #3: xling is undefined for English, so English-only fits never use it
    en_fams = [f for f in fams if f != "xling"]
    en_cols = feature_columns(df, en_fams)
    info["feature_families"] = fams
    info["families_by_method"] = {"gate_en": en_fams}

    def put(name, scores):
        if np.isfinite(scores).any():
            df[f"score__{name}"] = scores

    if en.any():
        for kind, suf in (("lr", ""), ("gbt", "_gbt")):
            put(f"gate_en{suf}", _fit_predict(df, train & en, all_rows, en_cols, "helps", kind, seed))
        put("gate_en_cbw", _fit_predict(df, train & en, all_rows, en_cols, "cb_wrong", "lr", seed))
        if ablations:
            for drop in _drop_sets(en_fams):
                put(f"gate_en_no_{'+'.join(drop)}", _fit_predict(df, train & en, all_rows,
                                                                 feature_columns(df, [x for x in en_fams if x not in drop]),
                                                                 "helps", "lr", seed))
    per_lang = {k: np.full(len(df), np.nan) for k in ["gate_lang", "gate_lang_gbt", "gate_lang_cbw"]
                + ([f"gate_lang_no_{'+'.join(d)}" for d in _drop_sets(fams)] if ablations else [])}
    for l in df["lang"].unique():
        lm = df["lang"].eq(l).to_numpy()
        lfams = en_fams if l == "en" else fams
        cols = feature_columns(df, lfams)
        for name, kind, target, c in [("gate_lang", "lr", "helps", cols), ("gate_lang_gbt", "gbt", "helps", cols),
                                      ("gate_lang_cbw", "lr", "cb_wrong", cols)] + \
                ([(f"gate_lang_no_{'+'.join(d)}", "lr", "helps", feature_columns(df, [x for x in lfams if x not in d]))
                  for d in _drop_sets(lfams)] if ablations else []):
            s = _fit_predict(df, train & lm, lm, c, target, kind, seed)
            per_lang[name][lm] = s[lm]
    for k, v in per_lang.items():
        put(k, v)
    onehot = pd.get_dummies(df["lang"], prefix="lang").astype(float)
    tmp = pd.concat([df, onehot], axis=1)
    # pooled: all families; English rows have xling NaN (median-imputed) and is_english/lang one-hot marks them
    put("gate_pooled", _fit_predict(tmp, train, all_rows, feature_columns(df, fams) + ["is_english"] + list(onehot.columns),
                                    "helps", "lr", seed))
    return df, info


def _drop_sets(fams: list[str]) -> list[tuple[str, ...]]:
    """Ablations: drop each family, plus both question-side families together (bm25 + question-only)."""
    out = [(f,) for f in fams]
    if "bm25" in fams and "question" in fams:
        out.append(("bm25", "question"))
    return out


TWOPART_PARTS = {"cbw": (["logit"], ["probe_en_cbw"], "cb_wrong"),
                 "ragright": (["bm25", "question"], [], "rag_in_acc"),
                 "top5": (["bm25", "question"], [], "ans_in_top5")}


def add_twopart(df: pd.DataFrame, seed: int = 13) -> pd.DataFrame:
    """EXPLORATORY two-part gate (DECISIONS.md #12), per language, trained on that language's train rows:
    p1 = p(closed-book wrong | logit signals, en-trained cb_wrong probe), p2 = p(RAG right | BM25 + question-only
    features) [variant: p(answer string in top-5 passages)]. Score = p1 * p2 (exact for p(helps) only if the two
    events are conditionally independent). Component probabilities are kept as tp_* columns (not scores)."""
    if "helps" not in df:
        return df
    train = df["split"].eq("train").to_numpy()
    parts = {}
    for name, (fams, extra, target) in TWOPART_PARTS.items():
        if target not in df or df[target].isna().all():
            continue
        cols = feature_columns(df, fams, [c for c in extra if c in df and df[c].notna().any()])
        out = np.full(len(df), np.nan)
        for l in df["lang"].unique():
            lm = df["lang"].eq(l).to_numpy()
            out[lm] = _fit_predict(df, train & lm, lm, cols, target, "lr", seed)[lm]
        df[f"tp_{name}"] = parts[name] = out
    if "cbw" in parts and "ragright" in parts:
        df["score__twopart_lang"] = parts["cbw"] * parts["ragright"]
    if "cbw" in parts and "top5" in parts and np.isfinite(parts["top5"]).any():
        df["score__twopart_lang_top5"] = parts["cbw"] * parts["top5"]
    return df


def add_single_scores(df: pd.DataFrame) -> pd.DataFrame:
    for s in SINGLE + REFERENCE:
        if s in df and df[s].notna().any():
            df[f"score__{s}"] = SIGNAL_ORIENTATION.get(s, 1) * df[s]
    if "helps" in df:
        df["score__oracle"] = df["label"].map({"helps": 3, "useless": 1, "wasted": 1, "hurts": 0}).astype(float)
    return df


def score_all(df: pd.DataFrame, hidden: dict, seed: int = 13, ablations: bool = True):
    df = add_probe(df, hidden, seed)
    df = add_single_scores(df)
    df, info = add_gates(df, seed, ablations)
    df = add_twopart(df, seed)
    return df, info


def methods(df: pd.DataFrame) -> list[str]:
    return [c[len("score__"):] for c in df.columns if c.startswith("score__")]
