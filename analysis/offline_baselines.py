"""Offline gate baselines from src/baselines (owner: baselines-engineer), evaluated from saved results.

- single_estimator: accuracy-tuned thresholds (Moskvoretskii et al. protocol), tuned on English cal
  (English-tuned threshold, RQ2) or on each language's cal.
- global_conformal: BalanceRAG-style ONE threshold on pooled cal rows (CRC and LTT), per alpha.
- llm_independent: question-side features (+ BM25 coverage when cached hits exist) + LR on pooled train.
- adaptive_rag: frozen multilingual encoder + LR on silver labels, pooled train (only with --adaptive-rag;
  loads a small CPU sentence encoder).
Learned baselines also get per-language CRC thresholds so they compare with LAG at equal alpha.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.experiments import ALPHAS, labelled, outcome
from analysis.load import load_hits
from src.conformal import crc_threshold


def add_scores(df: pd.DataFrame, hits_dir: Path | None = None, adaptive_rag: bool = False,
               cache_dir: Path | None = None, seed: int = 13) -> tuple[pd.DataFrame, dict]:
    info = {}
    if "helps" not in df:
        return df, info
    train = (df.split == "train") & df.helps.notna()
    try:
        from src.baselines import llm_independent as li
        hits = {l: load_hits(hits_dir, l) for l in df.lang.unique()}
        X = [li.features({"lang": r.lang, "question": r.question, "question_en": r.question_en}, hits[r.lang].get(r.id))
             for r in df.itertuples()]
        info["llm_independent_hits"] = int(sum(len(h) for h in hits.values()))
        m = li.fit([x for x, t in zip(X, train) if t], df.loc[train, "helps"].to_numpy(), seed)
        df["score__base_llm_independent"] = li.predict_proba(m, X)
    except Exception as e:  # a baseline failure must not stop the analysis
        warnings.warn(f"llm_independent skipped: {e}")
    if adaptive_rag:
        try:
            from src.baselines import adaptive_rag as ar
            cache = str(Path(cache_dir) / f"e5_{df.model.iloc[0]}.npy") if cache_dir else None
            E = ar.embed(df["question"].tolist(), cache=cache)
            clf = ar.fit(E[train.to_numpy()], ar.silver_labels(df.loc[train, "cb_in_acc"], df.loc[train, "rag_in_acc"]), seed)
            df["score__base_adaptive_rag"] = ar.predict_proba(clf, E)
        except Exception as e:
            warnings.warn(f"adaptive_rag skipped: {e}")
    return df, info


def table(df: pd.DataFrame, info: dict, alphas=ALPHAS, risk: str = "fnr", delta: float = 0.1) -> pd.DataFrame:
    from src.baselines import global_conformal as gc
    from src.baselines import single_estimator as se

    d = labelled(df)
    test, cal = d[d.split == "test"], d[d.split == "cal"]
    rows = []

    def add(lang, method, alpha, tau, g, retrieve, score):
        o = outcome(g, retrieve, score, info)
        o.pop("_correct"), o.pop("_retrieve")
        rows.append(dict(lang=lang, method=method, alpha=alpha, tau=tau, **o))

    for s in [*se.SIGNALS, "gate_en"]:
        c = f"score__{s}"
        if c not in d:
            continue
        en = cal[cal.lang == "en"]
        tau_en = se.tune_threshold(en[c], en.cb_in_acc, en.rag_in_acc) if len(en) else None
        for l in dict.fromkeys(test.lang):
            g, lc = test[test.lang == l], cal[cal.lang == l]
            if tau_en is not None:
                add(l, f"acc_tuned_en:{s}", np.nan, tau_en, g, se.decide(g[c], tau_en), s)
            if len(lc):
                t = se.tune_threshold(lc[c], lc.cb_in_acc, lc.rag_in_acc)
                add(l, f"acc_tuned_lang:{s}", np.nan, t, g, se.decide(g[c], t), s)
    if "score__gate_pooled" in d:
        for a in alphas:
            for meth in ("crc", "ltt"):
                t = gc.global_threshold(cal.score__gate_pooled, cal.helps, a, meth, delta, risk)
                for l in dict.fromkeys(test.lang):
                    g = test[test.lang == l]
                    add(l, f"global_{meth}:gate_pooled", a, t, g, gc.decide(g.score__gate_pooled, t), "gate_pooled")
    for b in ("base_llm_independent", "base_adaptive_rag"):
        c = f"score__{b}"
        if c not in d:
            continue
        for l in dict.fromkeys(test.lang):
            g, lc = test[test.lang == l], cal[cal.lang == l]
            add(l, f"{b}:p>0.5", np.nan, 0.5, g, g[c].to_numpy() > 0.5, b)
            for a in alphas:
                t = crc_threshold(lc[c], lc.helps, a, risk)
                add(l, f"{b}:lang_crc", a, t, g, g[c].to_numpy() > t, b)
    return pd.DataFrame(rows)
