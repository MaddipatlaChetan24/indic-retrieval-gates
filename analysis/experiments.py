"""All experiments (RQ1-RQ4, conformal transfer settings, label sweep, budget curves, ablations, statistics).

Every function takes a scored frame (analysis.scoring.score_all) and returns tidy DataFrames.
Evaluation is on `split == test` rows unless stated; calibration on `split == cal`; training on `split == train`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.scoring import methods
from analysis.stats import N_BOOT, SEED, auc, bootstrap_ci, ece, mcnemar, paired_bootstrap
from src.conformal import apply_thresholds, crc_threshold, realized_risk

ALPHAS = (0.1, 0.2, 0.3)
LABEL_BUDGETS = (50, 100, 200, 500)
GRID = np.round(np.linspace(0, 1, 21), 3)


def labelled(df):
    return df[df["label"].notna()] if "label" in df else df.iloc[0:0]


def _langs(df):
    return list(dict.fromkeys(df["lang"]))


# ---------------------------------------------------------------- correctness / descriptive
def accuracy_table(df: pd.DataFrame, n_boot=N_BOOT) -> pd.DataFrame:
    rows = []
    for (lang, split), g in [((l, "all"), df[df.lang == l]) for l in _langs(df)] + \
                            [((l, "test"), df[(df.lang == l) & (df.split == "test")]) for l in _langs(df)]:
        for p in ("cb", "rag"):
            for met in ("in_acc", "f1", "em"):
                c = f"{p}_{met}"
                if c not in g or g[c].isna().all():
                    continue
                v = g[c].dropna().to_numpy(float)
                pt, lo, hi = bootstrap_ci(np.mean, v, n_boot=n_boot)
                rows.append(dict(lang=lang, split=split, pass_=p, metric=met, n=len(v), value=pt, lo=lo, hi=hi))
    return pd.DataFrame(rows).rename(columns={"pass_": "pass"})


def class_table(df: pd.DataFrame) -> pd.DataFrame:
    d = labelled(df)
    if d.empty:
        return pd.DataFrame()
    out = []
    for keys, g in list(d.groupby(["lang"], sort=False)) + list(d.groupby(["lang", "subset"], sort=False)):
        keys = keys if isinstance(keys, tuple) else (keys,)
        r = dict(lang=keys[0], subset=keys[1] if len(keys) > 1 else "all", n=len(g))
        r.update({c: float((g["label"] == c).mean()) for c in ("helps", "hurts", "wasted", "useless")})
        out.append(r)
    return pd.DataFrame(out)


def qtype_table(df: pd.DataFrame) -> pd.DataFrame:
    d = labelled(df)
    if d.empty:
        return pd.DataFrame()
    qcols = [c for c in d.columns if c.startswith("qtype_")]
    d = d.assign(qtype=d[qcols].idxmax(axis=1).str[len("qtype_"):])
    g = d.groupby(["lang", "qtype"], sort=False)
    return g.agg(n=("id", "size"), cb_in_acc=("cb_in_acc", "mean"), rag_in_acc=("rag_in_acc", "mean"),
                 helps=("helps", "mean")).reset_index()


def signal_shift_table(df: pd.DataFrame) -> pd.DataFrame:
    """Mean signal by language and closed-book correctness (descriptive overconfidence check)."""
    sig = [c for c in ("max_entropy", "mean_entropy", "perplexity", "probe_en", "xling_disagree") if c in df]
    out = []
    for l in _langs(df):
        for cw, g in df[df.lang == l].groupby("cb_wrong"):
            r = dict(lang=l, cb_correct=int(cw == 0), n=len(g))
            r.update({f"mean_{s}": float(g[s].mean()) for s in sig})
            out.append(r)
    return pd.DataFrame(out)


def _padded(g: pd.DataFrame) -> pd.Series:
    return g["tr_mt_padded"].fillna(False).astype(bool) if "tr_mt_padded" in g else pd.Series(False, index=g.index)


def translated_pass_table(df: pd.DataFrame) -> pd.DataFrame:
    """In-Acc of the translated (English-question) pass. Clean number = parallel subset only (human answers_en);
    native rows may rely on MT gold (answers_en_mt), flagged by count."""
    if "tr_in_acc" not in df:
        return pd.DataFrame()
    rows = []
    for l in _langs(df):
        g = df[(df.lang == l) & df.tr_in_acc.notna()]
        if g.empty:
            continue
        par = g[g.subset == "parallel"]
        rows.append(dict(lang=l, n=len(g), acc_all=float(g.tr_in_acc.mean()), acc_all_no_mt=float(g.tr_in_acc_no_mt.mean()),
                         n_parallel=len(par), acc_parallel_clean=float(par.tr_in_acc.mean()) if len(par) else np.nan,
                         n_rows_with_mt_gold=int(g.tr_has_mt_gold.sum()),
                         n_mt_padded=int(_padded(g).sum()),
                         acc_native=float(g[g.subset == "native"].tr_in_acc.mean()),
                         acc_native_no_mt=float(g[g.subset == "native"].tr_in_acc_no_mt.mean()),
                         acc_native_unpadded=float(g[(g.subset == "native") & ~_padded(g)].tr_in_acc.mean()),
                         acc_cb_parallel=float(par.cb_in_acc.mean()) if len(par) and "cb_in_acc" in par else np.nan,
                         n_correct_only_via_mt=int(g.tr_correct_via_mt_only.sum()),
                         acc_strict=float(g.tr_in_acc_strict.mean())))
    return pd.DataFrame(rows)


def generation_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Per language x pass: answer length in generated tokens and share hitting the max_tokens cap."""
    rows = []
    for l in _langs(df):
        g = df[df.lang == l]
        for p, name in (("cb", "closed_book"), ("rag", "rag"), ("tr", "translated")):
            c = f"{p}_n_tokens"
            if c not in g or g[c].isna().all():
                continue
            n = g[c].dropna()
            cap = int(g["max_tokens"].iloc[0]) if "max_tokens" in g else 64
            rows.append(dict(lang=l, pass_=name, n=len(n), max_tokens=cap, mean_tokens=float(n.mean()),
                             median_tokens=float(n.median()), share_at_cap=float((n >= cap).mean())))
    return pd.DataFrame(rows).rename(columns={"pass_": "pass"})


def script_diagnostic(df: pd.DataFrame) -> pd.DataFrame:
    """Per language x pass: share of answers in Latin vs native script, and In-Acc under strict matching
    (answers only), + script-robust transliteration, + English aliases (answers_en). DECISIONS.md #5."""
    from src.evaluate import in_accuracy
    rows = []
    for l in _langs(df):
        g = df[df.lang == l]
        for p, name in (("cb", "closed_book"), ("rag", "rag"), ("tr", "translated")):
            if f"{p}_answer" not in g or g[f"{p}_answer"].isna().all():
                continue
            gg = g[g[f"{p}_answer"].notna()]
            sc = gg[f"{p}_script"].value_counts(normalize=True)
            ans, gold, gold_en = gg[f"{p}_answer"].tolist(), gg["answers"].tolist(), gg["answers_en"].tolist()
            base = [list(a) + (list(e) if p == "tr" else []) for a, e in zip(gold, gold_en)]
            strict = np.mean([in_accuracy(a, b, robust=False) for a, b in zip(ans, base)])
            translit = np.mean([in_accuracy(a, b, robust=True) for a, b in zip(ans, base)])
            full = np.mean([in_accuracy(a, list(b) + [x for x in e if x not in b], robust=True)
                            for a, b, e in zip(ans, base, gold_en)])
            lat = gg[f"{p}_script"] == "latin"
            rows.append(dict(lang=l, pass_=name, n=len(gg), share_latin=float(sc.get("latin", 0)),
                             share_native=float(sc.get("native", 0)), share_mixed=float(sc.get("mixed", 0)),
                             share_other=float(sc.get("other", 0)),
                             share_none=float(sc.get("none", 0)), n_with_answers_en=int(gg["answers_en"].map(len).gt(0).sum()),
                             in_acc_strict=strict, in_acc_translit=translit, in_acc_translit_en=full,
                             in_acc_strict_latin_answers=float(np.mean([in_accuracy(a, b, robust=False) for a, b, m in zip(ans, base, lat) if m])) if lat.any() else np.nan,
                             in_acc_robust_latin_answers=float(np.mean([in_accuracy(a, list(b) + list(e), robust=True) for a, b, e, m in zip(ans, base, gold_en, lat) if m])) if lat.any() else np.nan))
    return pd.DataFrame(rows).rename(columns={"pass_": "pass"})


# ---------------------------------------------------------------- RQ1
def _trained(m: str) -> bool:
    """Scores fitted on train rows (gates, probe-free baselines): evaluate on cal+test rows only."""
    return m.startswith(("gate_", "base_", "twopart"))


def rq1_auc(df: pd.DataFrame, n_boot=N_BOOT) -> pd.DataFrame:
    d = labelled(df)
    rows = []
    for m in methods(d):
        if m == "oracle":
            continue
        # trained gates are evaluated only on rows they were not trained on
        ev = d[d.split != "train"] if _trained(m) else d
        for l in _langs(ev):
            g = ev[(ev.lang == l) & ev[f"score__{m}"].notna()]
            for target in ("helps", "cb_wrong"):
                y, s = g[target].to_numpy(float), g[f"score__{m}"].to_numpy(float)
                pt, lo, hi = bootstrap_ci(auc, y, s, n_boot=n_boot)
                rows.append(dict(lang=l, method=m, target=target, n=len(g), n_pos=int(np.nansum(y)), auc=pt, lo=lo, hi=hi))
    return pd.DataFrame(rows)


def rq4_robustness(df: pd.DataFrame, n_boot=N_BOOT) -> pd.DataFrame:
    """RQ4 / single-signal AUC for 'helps' by subset. Parallel rows have human question_en (+ human answers_en);
    native rows use MT question_en; 'native_unpadded' drops rows whose MT gold is padded (DECISIONS.md #9).
    xling_disagree itself never uses gold; labels (cb/rag) never use answers_en_mt."""
    d = labelled(df)
    d = d[d.lang != "en"]
    rows = []
    subsets = {"all": lambda g: g, "parallel": lambda g: g[g.subset == "parallel"],
               "native": lambda g: g[g.subset == "native"],
               "native_unpadded": lambda g: g[(g.subset == "native") & ~_padded(g)]}
    for m in ("xling_disagree", "max_entropy", "mean_entropy", "perplexity", "probe_en",
              "gate_en", "gate_lang", "gate_pooled", "base_llm_independent"):
        if f"score__{m}" not in d:
            continue
        ev = d[d.split != "train"] if _trained(m) else d
        for l in _langs(ev):
            for name, f in subsets.items():
                g = f(ev[ev.lang == l])
                g = g[g[f"score__{m}"].notna()]
                if g.empty:
                    continue
                pt, lo, hi = bootstrap_ci(auc, g["helps"].to_numpy(float), g[f"score__{m}"].to_numpy(float), n_boot=n_boot)
                rows.append(dict(lang=l, method=m, subset=name, n=len(g), n_pos=int(g["helps"].sum()), auc=pt, lo=lo, hi=hi))
    return pd.DataFrame(rows)


def ece_table(df: pd.DataFrame) -> pd.DataFrame:
    d = labelled(df)
    d = d[d.split == "test"]
    rows = []
    for m in ("gate_en", "gate_lang", "gate_pooled", "probe_en"):
        if f"score__{m}" not in d:
            continue
        for l in _langs(d):
            g = d[(d.lang == l) & d[f"score__{m}"].notna()]
            rows.append(dict(lang=l, method=m, n=len(g), ece=ece(g["helps"], g[f"score__{m}"]),
                             mean_pred=float(g[f"score__{m}"].mean()), helps_rate=float(g["helps"].mean())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- outcomes of a retrieval decision
def _uses_xling(method: str, info: dict, lang: str = "") -> bool:
    """Whether the method needs the extra translated-question LM call."""
    if lang == "en":
        return False
    if method.startswith("xling"):
        return True
    return (method.startswith(("gate_lang", "gate_pooled")) and "xling" in info.get("feature_families", [])
            and "no_xling" not in method)


def _uses_bm25(method: str, info: dict) -> bool:
    """Whether the decision needs the BM25 search for every question (bm25 feature family, DECISIONS.md #11)."""
    if method.startswith(("twopart", "base_llm_independent")):
        return True
    fams = info.get("feature_families", [])
    return method.startswith("gate_") and "bm25" in fams and "no_bm25" not in method


def outcome(g: pd.DataFrame, retrieve: np.ndarray, method: str = "", info: dict | None = None, always=False) -> dict:
    retrieve = np.asarray(retrieve, bool)
    cb, rag = g["cb_in_acc"].to_numpy(float), g["rag_in_acc"].to_numpy(float)
    correct = np.where(retrieve, rag, cb)
    f1 = np.where(retrieve, g["rag_f1"].to_numpy(float), g["cb_f1"].to_numpy(float))
    helps, cbw = g["helps"].to_numpy(bool), g["cb_wrong"].to_numpy(bool)
    hurts = (g["label"] == "hurts").to_numpy()
    x = _uses_xling(method, info or {}, g["lang"].iloc[0] if len(g) else "")
    cb_lat = g["cb_latency"].to_numpy(float) if "cb_latency" in g else np.zeros(len(g))
    rag_lat = g["rag_latency"].to_numpy(float) if "rag_latency" in g else np.zeros(len(g))
    tr_lat = g["tr_latency"].to_numpy(float) if ("tr_latency" in g and x) else np.zeros(len(g))
    if always:
        lm, lat = np.ones(len(g)), rag_lat
    else:
        lm = 1 + x + retrieve
        lat = cb_lat + np.nan_to_num(tr_lat) + retrieve * rag_lat
    return dict(n_test=len(g), budget=float(retrieve.mean()), fnr=realized_risk(retrieve, helps, "fnr"),
                miss=realized_risk(retrieve, helps, "miss"), acc_in=float(correct.mean()), acc_f1=float(f1.mean()),
                # reported, not controlled (DECISIONS.md #1)
                acc_loss_vs_always=float(rag.mean() - correct.mean()) if len(g) else np.nan,
                overconf=float((~retrieve[cbw]).mean()) if cbw.any() else np.nan,
                underconf=float(retrieve[~cbw].mean()) if (~cbw).any() else np.nan,
                hurts_retrieved=float((retrieve & hurts).mean()), retr_calls=float(retrieve.mean()),
                # BM25 searches incl. the gate's own feature search (= 1 for gates using the bm25 family)
                search_calls=1.0 if (always or _uses_bm25(method, info or {})) else float(retrieve.mean()),
                lm_calls=float(lm.mean()), latency_s=float(np.nanmean(lat)) if len(lat) else np.nan,
                _correct=correct, _retrieve=retrieve)


def settings_table(df: pd.DataFrame, info: dict, alphas=ALPHAS, risk="fnr", single=("max_entropy", "mean_entropy", "perplexity", "probe_en")):
    """Transfer settings + RQ2 single-signal English-threshold transfer. Returns (table, decisions)."""
    d = labelled(df)
    test, cal = d[d.split == "test"], d[d.split == "cal"]
    rows, decisions = [], {}
    langs = _langs(test)

    def add(alpha, lang, setting, score, tau, n_cal, g, retrieve, always=False):
        o = outcome(g, retrieve, score or "", info, always)
        decisions[(alpha, lang, setting)] = (g["id"].to_numpy(), o.pop("_correct"), o.pop("_retrieve"))
        rows.append(dict(alpha=alpha, lang=lang, setting=setting, score=score, tau=tau, n_cal=n_cal, **o))

    def tau_from(score, mask):
        c = cal[mask & cal[f"score__{score}"].notna()]
        return crc_threshold(c[f"score__{score}"], c["helps"], alpha, risk), int(c["helps"].sum())

    for alpha in alphas:
        en_cal = cal.lang.eq("en")
        taus_en = {s: tau_from(s, en_cal) for s in ["gate_en", *single] if f"score__{s}" in d and en_cal.any()}
        glob = tau_from("gate_pooled", cal.lang.notna()) if "score__gate_pooled" in d else None
        for l in langs:
            g = test[test.lang == l]
            lc = cal.lang.eq(l)
            add(alpha, l, "never", None, np.nan, 0, g, np.zeros(len(g), bool))
            add(alpha, l, "always", None, np.nan, 0, g, np.ones(len(g), bool), always=True)
            add(alpha, l, "oracle", "oracle", np.nan, 0, g, g["helps"].to_numpy(bool))
            for setting, score, tau_n in [
                ("en_only", "gate_en", taus_en.get("gate_en")),
                ("en_gate+lang_thr", "gate_en", tau_from("gate_en", lc) if "score__gate_en" in d else None),
                ("full_lang", "gate_lang", tau_from("gate_lang", lc) if "score__gate_lang" in d else None),
                ("pooled+mondrian", "gate_pooled", tau_from("gate_pooled", lc) if "score__gate_pooled" in d else None),
                ("pooled+global", "gate_pooled", glob),
                ("twopart_lang", "twopart_lang", tau_from("twopart_lang", lc) if "score__twopart_lang" in d else None),
                ("twopart_lang_top5", "twopart_lang_top5",
                 tau_from("twopart_lang_top5", lc) if "score__twopart_lang_top5" in d else None),
            ] + [(f"en_thr:{s}", s, taus_en.get(s)) for s in single] + \
                    [(f"lang_thr:{s}", s, tau_from(s, lc) if f"score__{s}" in d else None) for s in single]:
                if tau_n is None or f"score__{score}" not in g or g[f"score__{score}"].isna().all():
                    continue
                tau, n_cal = tau_n
                add(alpha, l, setting, score, tau, n_cal, g, apply_thresholds(g[f"score__{score}"].fillna(np.inf), g["lang"], tau))
    return pd.DataFrame(rows), decisions


def label_sweep(df: pd.DataFrame, alphas=ALPHAS, budgets=LABEL_BUDGETS, reps=50, risk="fnr", seed=SEED,
                score="gate_en") -> pd.DataFrame:
    """en-trained gate + per-language threshold from k labelled questions of that language.
    Calibration pool: that language's train+cal rows (unused by the en gate); for en, cal only."""
    d = labelled(df)
    if f"score__{score}" not in d:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    rows = []
    for l in _langs(d):
        test = d[(d.lang == l) & (d.split == "test")]
        pool = d[(d.lang == l) & (d.split.isin(["cal"] if l == "en" else ["train", "cal"]))]
        s_pool, h_pool = pool[f"score__{score}"].to_numpy(float), pool["helps"].to_numpy(float)
        s_test = test[f"score__{score}"].to_numpy(float)
        for alpha in alphas:
            for k in budgets:
                if k > len(pool):
                    rows.append(dict(lang=l, alpha=alpha, k=k, pool=len(pool), reps=0))
                    continue
                res = []
                for _ in range(reps):
                    idx = rng.choice(len(pool), k, replace=False)
                    tau = crc_threshold(s_pool[idx], h_pool[idx], alpha, risk)
                    o = outcome(test, s_test > tau)
                    res.append((o["fnr"], o["budget"], o["acc_in"]))
                r = np.array(res, float)
                rows.append(dict(lang=l, alpha=alpha, k=k, pool=len(pool), reps=reps,
                                 fnr_mean=np.nanmean(r[:, 0]), fnr_sd=np.nanstd(r[:, 0]),
                                 budget_mean=r[:, 1].mean(), budget_sd=r[:, 1].std(),
                                 acc_mean=r[:, 2].mean(), acc_sd=r[:, 2].std()))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- budget curves
def _order(score, seed=SEED):
    s = np.asarray(score, float)
    s = np.where(np.isnan(s), -np.inf, s)
    tie = np.random.default_rng(seed).random(len(s))
    return np.lexsort((tie, -s))


def curve(cb, rag, score, grid=GRID):
    """Accuracy when retrieving for the top-b fraction by score, for each b in grid."""
    cb, rag = np.asarray(cb, float), np.asarray(rag, float)
    n = len(cb)
    gain = (rag - cb)[_order(score)]
    cum = np.concatenate([[0], np.cumsum(gain)])
    k = np.round(np.asarray(grid) * n).astype(int)
    return (cb.sum() + cum[k]) / n


def curve_auc(cb, rag, score, grid=GRID):
    a = curve(cb, rag, score, grid)
    return float(np.sum((a[1:] + a[:-1]) / 2 * np.diff(grid)))


def budget_curves(df: pd.DataFrame, n_boot=N_BOOT):
    """Returns (curves long table, AUC table with bootstrap CIs). Random = expected (linear) curve."""
    d = labelled(df)
    test = d[d.split == "test"]
    crows, arows = [], []
    for l in _langs(test):
        g = test[test.lang == l]
        cb, rag = g["cb_in_acc"].to_numpy(float), g["rag_in_acc"].to_numpy(float)
        ms = [m for m in methods(g) if g[f"score__{m}"].notna().all()]
        for m in ms + ["random"]:
            s = g[f"score__{m}"].to_numpy(float) if m != "random" else None
            if m == "random":
                acc = cb.mean() + GRID * (rag.mean() - cb.mean())
                pt, lo, hi = bootstrap_ci(lambda c, r: (c.mean() + r.mean()) / 2, cb, rag, n_boot=n_boot)
            else:
                acc = curve(cb, rag, s)
                pt, lo, hi = bootstrap_ci(lambda c, r, sc: curve_auc(c, r, sc), cb, rag, s, n_boot=n_boot)
            crows += [dict(lang=l, method=m, budget=b, acc_in=a) for b, a in zip(GRID, acc)]
            arows.append(dict(lang=l, method=m, n_test=len(g), auc=pt, lo=lo, hi=hi))
    return pd.DataFrame(crows), pd.DataFrame(arows)


def ablation_table(df: pd.DataFrame, auc_tab: pd.DataFrame) -> pd.DataFrame:
    """Gate ROC-AUC ('helps', test) and budget-curve AUC with each feature family dropped (and bm25+question
    together), with the extra cost of the dropped family (src.gate.FAMILY_COST)."""
    from src.gate import FAMILY_COST
    d = labelled(df)
    test = d[d.split == "test"]
    rows = []
    for base in ("gate_en", "gate_lang"):
        variants = [m for m in methods(test) if m == base or m.startswith(f"{base}_no_") or m == f"{base}_gbt"]
        for l in _langs(test):
            g = test[test.lang == l]
            full = auc(g["helps"], g.get(f"score__{base}", pd.Series(np.nan, index=g.index)))
            bfull = auc_tab[(auc_tab.lang == l) & (auc_tab.method == base)]["auc"]
            for m in variants:
                a = auc(g["helps"], g[f"score__{m}"])
                bauc = auc_tab[(auc_tab.lang == l) & (auc_tab.method == m)]["auc"]
                dropped = m.split("_no_")[1] if "_no_" in m else ("(gbt)" if m.endswith("_gbt") else "(none)")
                b = float(bauc.iloc[0]) if len(bauc) else np.nan
                rows.append(dict(base=base, lang=l, variant=m, dropped=dropped, roc_auc=a, delta_roc_auc=a - full,
                                 budget_auc=b, delta_budget_auc=b - float(bfull.iloc[0]) if len(bfull) else np.nan,
                                 dropped_cost="; ".join(FAMILY_COST.get(f, "") for f in dropped.split("+"))
                                 if "_no_" in m else ""))
    return pd.DataFrame(rows)


def twopart_components(df: pd.DataFrame, n_boot=N_BOOT) -> pd.DataFrame:
    """Exploratory two-part gate: AUC of each component for its own target and of the product for 'helps'
    (cal+test rows, i.e. rows not used for training)."""
    d = labelled(df)
    d = d[d.split != "train"]
    rows = []
    specs = [("tp_cbw", "cb_wrong"), ("tp_ragright", "rag_in_acc"), ("tp_top5", "ans_in_top5"),
             ("tp_cbw", "helps"), ("tp_ragright", "helps"), ("score__twopart_lang", "helps"),
             ("score__twopart_lang_top5", "helps"), ("score__gate_lang", "helps"), ("score__max_entropy", "helps")]
    for l in _langs(d):
        g = d[d.lang == l]
        for col, target in specs:
            if col not in g or target not in g:
                continue
            h = g[g[col].notna() & g[target].notna()]
            if h.empty:
                continue
            pt, lo, hi = bootstrap_ci(auc, h[target].to_numpy(float), h[col].to_numpy(float), n_boot=n_boot)
            rows.append(dict(lang=l, score=col.replace("score__", ""), target=target, n=len(h),
                             pos_rate=float(h[target].mean()), auc=pt, lo=lo, hi=hi))
        if {"cb_wrong", "rag_in_acc"} <= set(g):
            # dependence check: helps rate vs product of marginals (conditional independence would make them close)
            rows.append(dict(lang=l, score="independence_check", target="helps", n=len(g), pos_rate=float(g.helps.mean()),
                             auc=np.nan, lo=np.nan, hi=np.nan,
                             marginal_product=float(g.cb_wrong.mean() * g.rag_in_acc.mean())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- statistics
COMPARISONS = [("en_gate+lang_thr", "en_only"), ("full_lang", "en_only"), ("pooled+mondrian", "pooled+global"),
               ("full_lang", "en_gate+lang_thr"),
               # exploratory two-part gate (DECISIONS.md #12) vs LAG and max entropy, same alpha, Mondrian thresholds
               ("twopart_lang", "full_lang"), ("twopart_lang", "lang_thr:max_entropy"),
               ("twopart_lang_top5", "full_lang")]


def paired_tests(decisions: dict, n_boot=N_BOOT) -> pd.DataFrame:
    rows = []
    for (alpha, lang, a) in decisions:
        for (x, y) in COMPARISONS:
            if a != x or (alpha, lang, y) not in decisions:
                continue
            ida, ca, ra = decisions[(alpha, lang, x)]
            idb, cb_, rb = decisions[(alpha, lang, y)]
            assert (ida == idb).all()
            acc = paired_bootstrap(ca, cb_, n_boot)
            bud = paired_bootstrap(ra, rb, n_boot)
            mc = mcnemar(ca, cb_)
            rows.append(dict(alpha=alpha, lang=lang, a=x, b=y, n=len(ca), acc_diff=acc["diff"], acc_lo=acc["lo"],
                             acc_hi=acc["hi"], acc_p_boot=acc["p"], mcnemar_a_only=mc["a_only"],
                             mcnemar_b_only=mc["b_only"], mcnemar_p=mc["p"], budget_diff=bud["diff"],
                             budget_lo=bud["lo"], budget_hi=bud["hi"]))
    return pd.DataFrame(rows)


AUC_COMPARISONS = [("gate_lang", "max_entropy"), ("gate_en", "max_entropy"), ("gate_lang", "gate_en"),
                   ("gate_pooled", "gate_en"), ("probe_en", "max_entropy"), ("gate_lang", "gate_lang_no_xling"),
                   ("gate_lang", "gate_lang_no_bm25"), ("gate_lang", "gate_lang_no_question"),
                   ("gate_lang", "gate_lang_no_bm25+question"),
                   ("twopart_lang", "gate_lang"), ("twopart_lang", "max_entropy"), ("twopart_lang_top5", "gate_lang")]


def paired_auc_tests(df: pd.DataFrame, n_boot=N_BOOT, seed=SEED) -> pd.DataFrame:
    """Paired bootstrap of budget-curve AUC differences (same resampled rows for both methods)."""
    d = labelled(df)
    test = d[d.split == "test"]
    rows = []
    rng = np.random.default_rng(seed)
    for l in _langs(test):
        g = test[test.lang == l]
        cb, rag = g["cb_in_acc"].to_numpy(float), g["rag_in_acc"].to_numpy(float)
        for a, b in AUC_COMPARISONS:
            if f"score__{a}" not in g or f"score__{b}" not in g or g[[f"score__{a}", f"score__{b}"]].isna().any().any():
                continue
            sa, sb = g[f"score__{a}"].to_numpy(float), g[f"score__{b}"].to_numpy(float)
            diff = curve_auc(cb, rag, sa) - curve_auc(cb, rag, sb)
            n = len(g)
            bs = np.array([curve_auc(cb[i], rag[i], sa[i]) - curve_auc(cb[i], rag[i], sb[i])
                           for i in rng.integers(0, n, (n_boot, n))]) if n > 1 else np.array([np.nan])
            rows.append(dict(lang=l, a=a, b=b, n=n, auc_diff=diff, lo=np.nanquantile(bs, .025), hi=np.nanquantile(bs, .975),
                             p_boot=float(min(1, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- size trend (across models)
def size_trend(T: dict, alpha: float = 0.2) -> pd.DataFrame:
    """Per model x lang (models of different size): closed-book / RAG In-Acc (test split, bootstrap CI), helps rate
    (all labelled rows), max-entropy ROC-AUC for 'helps' vs for 'closed-book wrong' (all labelled rows, as RQ1),
    and the realized missed-gain rate of the full per-language Mondrian gate at alpha (test)."""
    acc, cls, rq1, st = (T.get(k, pd.DataFrame()) for k in ("accuracy", "gain_classes", "rq1_auc", "settings"))
    if acc.empty:
        return pd.DataFrame()
    rows = []
    for (model, lang), _ in acc.groupby(["model", "lang"], sort=False):
        r = dict(model=model, lang=lang)
        for p in ("cb", "rag"):
            a = acc[(acc.model == model) & (acc.lang == lang) & (acc.split == "test") & (acc["pass"] == p) & (acc.metric == "in_acc")]
            if len(a):
                r.update({f"{p}_in_acc": a.value.iloc[0], f"{p}_lo": a.lo.iloc[0], f"{p}_hi": a.hi.iloc[0], "n_test": int(a.n.iloc[0])})
        if not cls.empty:
            c = cls[(cls.model == model) & (cls.lang == lang) & (cls.subset == "all")]
            if len(c):
                r.update(n_labelled=int(c.n.iloc[0]), helps=c.helps.iloc[0], hurts=c.hurts.iloc[0])
        for target, k in (("helps", "gain"), ("cb_wrong", "cbw")):
            if rq1.empty:
                continue
            a = rq1[(rq1.model == model) & (rq1.lang == lang) & (rq1.method == "max_entropy") & (rq1.target == target)]
            if len(a):
                r.update({f"maxent_auc_{k}": a.auc.iloc[0], f"maxent_auc_{k}_lo": a.lo.iloc[0], f"maxent_auc_{k}_hi": a.hi.iloc[0]})
        if not st.empty:
            a = st[(st.model == model) & (st.lang == lang) & (st.setting == "full_lang") & (st.alpha == alpha)]
            if len(a):
                r.update({f"full_lang_fnr_a{alpha}": a.fnr.iloc[0], f"full_lang_budget_a{alpha}": a.budget.iloc[0],
                          f"full_lang_acc_a{alpha}": a.acc_in.iloc[0]})
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- online baselines (FLARE, DRAGIN, ...)
def common_ids(df: pd.DataFrame, baseline_rows: dict) -> dict:
    """Per language: test ids covered by EVERY generation-time baseline file and by the consistency pass
    (when present). All methods in the baseline comparison are evaluated on exactly these ids."""
    d = labelled(df)
    out = {}
    for l in _langs(d):
        test = d[(d.lang == l) & (d.split == "test")]
        sets = [set(test.id)]
        sets += [{r["id"] for r in brs} for (lang, _), brs in baseline_rows.items() if lang == l]
        if "score__eigval_laplacian" in test and test["score__eigval_laplacian"].notna().any():
            sets.append(set(test.loc[test["score__eigval_laplacian"].notna(), "id"]))
        if len(sets) > 1:
            out[l] = set.intersection(*sets)
    return out


def online_baselines(df: pd.DataFrame, baseline_rows: dict, decisions: dict, alphas=ALPHAS) -> pd.DataFrame:
    """FLARE / DRAGIN (generation-time) vs our settings, ALL restricted to the same per-language id set."""
    from src.evaluate import score_row
    common = common_ids(df, baseline_rows)
    en_alias = dict(zip(df.id, df.answers_en)) if "answers_en" in df else {}
    rows = []
    for l, ids in common.items():
        for (lang, name), brs in baseline_rows.items():
            if lang != l:
                continue
            brs = [r for r in brs if r["id"] in ids]
            if not brs:
                continue
            sc = [score_row(r, en_alias.get(r["id"])) for r in brs]
            rows.append(dict(lang=l, method=f"baseline:{name}", alpha=np.nan, n=len(brs),
                             acc_in=np.mean([x["in_acc"] for x in sc]), acc_f1=np.mean([x["f1"] for x in sc]),
                             retr_calls=np.mean([r.get("n_retrieval_calls", np.nan) for r in brs]),
                             retr_rate=np.mean([(r.get("n_retrieval_calls") or 0) > 0 for r in brs]),
                             lm_calls=np.mean([r.get("n_lm_calls", np.nan) for r in brs]),
                             latency_s=np.mean([r.get("latency_s", np.nan) for r in brs])))
        for (alpha, lang, setting), (tid, corr, ret) in decisions.items():
            if lang != l or ":" in setting or (setting in ("never", "always", "oracle") and alpha != alphas[0]):
                continue
            m = np.isin(tid, list(ids))
            if m.any():
                rows.append(dict(lang=l, method=setting, alpha=np.nan if setting in ("never", "always", "oracle") else alpha,
                                 n=int(m.sum()), acc_in=float(corr[m].mean()), retr_rate=float(ret[m].mean())))
    return pd.DataFrame(rows)


def budget_auc_common(df: pd.DataFrame, baseline_rows: dict, n_boot=N_BOOT) -> pd.DataFrame:
    """Budget-curve AUC of every score (incl. the 5-sample consistency reference) on the common id set."""
    common = common_ids(df, baseline_rows)
    if not common:
        return pd.DataFrame()
    sub = df[df.id.isin(set().union(*common.values()))]
    _, auc_tab = budget_curves(sub, n_boot)
    return auc_tab.assign(id_set="common")


def _matched_topk(score: np.ndarray, k: int) -> np.ndarray:
    r = np.zeros(len(score), bool)
    r[_order(score)[:k]] = True
    return r


def baseline_tests(df: pd.DataFrame, baseline_rows: dict, decisions: dict, info: dict, alpha: float = 0.2,
                   n_boot=N_BOOT) -> pd.DataFrame:
    """Paired comparisons of each generation-time baseline (FLARE, DRAGIN) on the common id set (same ids as
    tables/online_baselines.csv) against: always-RAG; max entropy retrieving for the same NUMBER of questions on
    those ids (matched budget = baseline's share of questions with >= 1 retrieval); LAG full per-language at alpha.
    acc diff = baseline - comparator (paired bootstrap 95% CI), exact McNemar p."""
    from src.evaluate import score_row
    common = common_ids(df, baseline_rows)
    en_alias = dict(zip(df.id, df.answers_en)) if "answers_en" in df else {}
    d = labelled(df)
    rows = []
    for l, ids in common.items():
        g = d[(d.lang == l) & d.id.isin(ids)].sort_values("id")
        if g.empty:
            continue
        cb, rag = g.cb_in_acc.to_numpy(float), g.rag_in_acc.to_numpy(float)
        lag = decisions.get((alpha, l, "full_lang"))
        for (lang, name), brs in baseline_rows.items():
            if lang != l:
                continue
            br = {r["id"]: r for r in brs if r["id"] in ids}
            if set(br) != set(g.id):
                continue
            b = [br[i] for i in g.id]
            bc = np.array([score_row(r, en_alias.get(r["id"]))["in_acc"] for r in b], float)
            bret = np.array([(r.get("n_retrieval_calls") or 0) > 0 for r in b])
            blm = float(np.mean([r.get("n_lm_calls", np.nan) for r in b]))
            k = int(bret.sum())
            comps = [("always_rag", rag, np.ones(len(g), bool), 1.0)]
            if "score__max_entropy" in g:
                mr = _matched_topk(g["score__max_entropy"].to_numpy(float), k)
                comps.append(("max_entropy@matched_budget", np.where(mr, rag, cb), mr, 1 + mr.mean()))
            if lag is not None:
                tid, corr, ret = lag
                pos = {i: j for j, i in enumerate(tid)}
                if all(i in pos for i in g.id):
                    jj = [pos[i] for i in g.id]
                    lm = 1 + _uses_xling("gate_lang", info, l) + ret[jj].mean()
                    comps.append((f"LAG full_lang (alpha={alpha})", corr[jj].astype(float), ret[jj], lm))
            for cname, cc, cret, clm in comps:
                pb, mc = paired_bootstrap(bc, cc, n_boot), mcnemar(bc, cc)
                rows.append(dict(lang=l, baseline=name, comparator=cname, n=len(g), baseline_acc=bc.mean(),
                                 comparator_acc=float(np.mean(cc)), acc_diff=pb["diff"], acc_lo=pb["lo"], acc_hi=pb["hi"],
                                 p_boot=pb["p"], mcnemar_baseline_only=mc["a_only"], mcnemar_comparator_only=mc["b_only"],
                                 mcnemar_p=mc["p"], baseline_retr_rate=float(bret.mean()),
                                 baseline_retr_calls=float(np.mean([r.get("n_retrieval_calls") or 0 for r in b])),
                                 comparator_retr_rate=float(np.mean(cret)), baseline_lm_calls=blm,
                                 comparator_lm_calls=float(clm)))
    return pd.DataFrame(rows)


def adaptive_rag_table(df: pd.DataFrame, alpha: float = 0.2, risk: str = "fnr", n_boot=N_BOOT, seed=SEED,
                       score: str = "base_adaptive_rag") -> pd.DataFrame:
    """Adaptive-RAG classifier baseline (frozen multilingual-E5-small + LR, target closed-book wrong, pooled train;
    src/baselines/adaptive_rag.py) on the test split, same protocol as the LAG gates: ROC-AUC for helps and for
    closed-book wrong; per-language CRC threshold on that language's cal rows at alpha -> acc / budget / missed-gain;
    budget-curve AUC (bootstrap CI) and paired bootstrap of the budget-AUC difference vs max entropy."""
    d = labelled(df)
    if f"score__{score}" not in d:
        return pd.DataFrame()
    test, cal = d[d.split == "test"], d[d.split == "cal"]
    rng = np.random.default_rng(seed)
    rows = []
    for l in _langs(test):
        g, c = test[test.lang == l], cal[cal.lang == l]
        s, me = g[f"score__{score}"].to_numpy(float), g["score__max_entropy"].to_numpy(float)
        cb, rag = g["cb_in_acc"].to_numpy(float), g["rag_in_acc"].to_numpy(float)
        r = dict(lang=l, method=score, n_test=len(g), alpha=alpha)
        for target, k in (("helps", "auc_helps"), ("cb_wrong", "auc_cbw")):
            pt, lo, hi = bootstrap_ci(auc, g[target].to_numpy(float), s, n_boot=n_boot)
            r.update({k: pt, f"{k}_lo": lo, f"{k}_hi": hi})
        tau = crc_threshold(c[f"score__{score}"], c["helps"], alpha, risk)
        o = outcome(g, s > tau, score)
        r.update(tau=tau, n_cal_helps=int(c["helps"].sum()), acc_in=o["acc_in"], budget=o["budget"], fnr=o["fnr"],
                 lm_calls=o["lm_calls"], acc_always=float(rag.mean()), acc_never=float(cb.mean()))
        pt, lo, hi = bootstrap_ci(lambda a, b, x: curve_auc(a, b, x), cb, rag, s, n_boot=n_boot)
        r.update(budget_auc=pt, budget_auc_lo=lo, budget_auc_hi=hi, budget_auc_max_entropy=curve_auc(cb, rag, me))
        n = len(g)
        bs = np.array([curve_auc(cb[i], rag[i], s[i]) - curve_auc(cb[i], rag[i], me[i]) for i in rng.integers(0, n, (n_boot, n))])
        r.update(budget_auc_diff_vs_max_entropy=r["budget_auc"] - r["budget_auc_max_entropy"],
                 diff_lo=float(np.quantile(bs, .025)), diff_hi=float(np.quantile(bs, .975)),
                 diff_p_boot=float(min(1, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))))
        rows.append(r)
    return pd.DataFrame(rows)
