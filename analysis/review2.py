"""Round-2 review analyses (REVIEW.md round 2: New 1, New 2, New 8, New 10, N2, N3). Offline, no LLM.

    python -m analysis.review2 --results results --out analysis [--models ...] [--n-boot-10k 10000]

Writes into {out}/tables:
  rq1_diff_all.csv          Indic - English AUC difference, both targets (helps, cb_wrong), 4 signals, subsets
                            all/native/parallel, 10,000 bootstrap resamples (same design as rq1_diff.csv).
  rq1_diff_summary.csv      per models-group x target x subset (x signal, 'all' = pooled over signals): significant
                            drops / rises (p<.05) out of model x lang x signal cells, range of Indic and English AUCs.
  guarantee_shift.csv       per-language thresholds calibrated on one question source (native|parallel), tested on
                            the other, within each language; realized missed-gain, budget, In-Accuracy.
  guarantee_shift_counts.csv cells (lang x alpha) within alpha per setting x direction x row set.
  adaptive_rag_tests.csv    Adaptive-RAG classifier (per-language CRC threshold at alpha=.2, test split) vs always-RAG,
                            max entropy at matched budget, LAG full per-language; paired bootstrap + McNemar.
  pvalues_10k.csv           key p-values recomputed with 10,000 resamples next to the 1,000-resample values.
  dedup_sensitivity.csv     settings (alpha=.2) and RQ1 AUCs with near-duplicate cross-split native questions dropped.
  accuracy_by_subset.csv    closed-book / RAG / translated-pass In-Accuracy by language x subset (incl. en parallel).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata

from analysis import experiments as X
from analysis import rq1_confound as RC
from analysis.experiments import ALPHAS, _matched_topk, curve_auc, labelled, outcome
from analysis.load import LANG_ORDER
from analysis.stats import bootstrap_ci, mcnemar, paired_bootstrap
from analysis.tables import write
from src.conformal import crc_threshold

N_BOOT_10K = 10_000
SEED = 13
EPS = 1e-9
GROUPS = {"all models": None, "7B+8B": ["qwen2.5-7b", "llama3.1-8b"]}

# ------------------------------------------------------------------ near-duplicates (FINDINGS.md "6 near-duplicate
# native question pairs cross splits (te 4, bn 2)"). The ids were not recorded there; they are re-identified by
# scanning native rows of different splits for character-sequence similarity >= .80 of the normalised Indic question
# with a shared normalised gold answer (or similarity >= .95), then kept only if the human/MT English questions ask
# the same thing. Core: identical questions (4 te + 2 bn, matching the recorded count). Extended: also the same fact
# asked in different words (hi 1, te 1 with different gold, bn 2). Dropped: the non-train member of each pair.
DUP_CORE = [("te-nat-0045", "te-nat-0078"), ("te-nat-0146", "te-nat-0409"), ("te-nat-0154", "te-nat-0343"),
            ("te-nat-0162", "te-nat-0486"), ("bn-nat-0161", "bn-nat-0169"), ("bn-nat-0305", "bn-nat-0344")]
DUP_EXTRA = [("hi-nat-0070", "hi-nat-0178"), ("te-nat-0108", "te-nat-0304"), ("bn-nat-0071", "bn-nat-0396"),
             ("bn-nat-0091", "bn-nat-0476")]
RQ1_METHODS = ("max_entropy", "mean_entropy", "perplexity", "probe_en", "xling_disagree", "gate_en", "gate_lang",
               "gate_pooled")


def _p(bs: np.ndarray) -> float:
    bs = bs[~np.isnan(bs)]
    return float(min(1, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))) if len(bs) else np.nan


def _with_model(t: pd.DataFrame, model: str) -> pd.DataFrame:
    return t if t.empty else t.assign(model=model)[["model", *[c for c in t.columns if c != "model"]]]


def boot_auc(y: np.ndarray, s: np.ndarray, idx: np.ndarray, chunk: int = 2000) -> np.ndarray:
    """Vectorised ROC-AUC (average ranks, ties 1/2) for every row of the index matrix idx (n_boot x n)."""
    y, s = np.asarray(y, bool), np.asarray(s, float)
    out = np.empty(len(idx))
    for a in range(0, len(idx), chunk):
        ii = idx[a:a + chunk]
        Y, R = y[ii], rankdata(s[ii], axis=1)
        n1 = Y.sum(1).astype(float)
        n0 = Y.shape[1] - n1
        with np.errstate(invalid="ignore", divide="ignore"):
            out[a:a + chunk] = np.where((n1 > 0) & (n0 > 0), ((R * Y).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0), np.nan)
    return out


# ------------------------------------------------------------------ item 1: RQ1 differences, both targets, 10k
def rq1_diff_all(df: pd.DataFrame, n_boot: int = N_BOOT_10K, seed: int = SEED) -> pd.DataFrame:
    """Same design as rq1_confound.diff_table (independent resampling per language for all/native, paired by item for
    parallel), vectorised so 10,000 resamples are cheap."""
    d = labelled(df)
    if "en" not in set(d.lang):
        return pd.DataFrame()
    d = d.assign(item=[RC.item_key(i, l) for i, l in zip(d.id, d.lang)])
    langs = [l for l in LANG_ORDER if l in set(d.lang) and l != "en"]
    rows = []
    for sig in [s for s in RC.DIFF_SIGNALS if f"score__{s}" in d]:
        for target in RC.TARGETS:
            for sub in ("all", "native", "parallel"):
                en = RC._subset(d[(d.lang == "en") & d[f"score__{sig}"].notna()], sub)
                for l in langs:
                    rng = np.random.default_rng(seed)
                    g = RC._subset(d[(d.lang == l) & d[f"score__{sig}"].notna()], sub)
                    if sub == "parallel":
                        common = sorted(set(g.item) & set(en.item))
                        g, e = g.set_index("item").loc[common], en.set_index("item").loc[common]
                    else:
                        e = en
                    yl, sl = g[target].to_numpy(float), g[f"score__{sig}"].to_numpy(float)
                    ye, se = e[target].to_numpy(float), e[f"score__{sig}"].to_numpy(float)
                    if len(yl) < 2 or len(ye) < 2:
                        continue
                    il = rng.integers(0, len(yl), (n_boot, len(yl)))
                    ie = il if sub == "parallel" else rng.integers(0, len(ye), (n_boot, len(ye)))
                    al, ae = RC.fast_auc(yl, sl), RC.fast_auc(ye, se)
                    bs = boot_auc(yl, sl, il) - boot_auc(ye, se, ie)
                    v = bs[~np.isnan(bs)]
                    rows.append(dict(subset=sub, signal=sig, target=target, lang=l,
                                     bootstrap="paired by parallel item" if sub == "parallel" else "independent per language",
                                     n_boot=n_boot, n_lang=len(yl), n_pos_lang=int(np.nansum(yl)), n_en=len(ye),
                                     n_pos_en=int(np.nansum(ye)), auc_lang=al, auc_en=ae, diff=al - ae,
                                     lo=float(np.quantile(v, .025)), hi=float(np.quantile(v, .975)), p_boot=_p(bs)))
    return pd.DataFrame(rows)


def rq1_diff_summary(t: pd.DataFrame, level: float = 0.05) -> pd.DataFrame:
    if t.empty:
        return t
    rows = []
    for gname, ms in GROUPS.items():
        g0 = t if ms is None else t[t.model.isin(ms)]
        if g0.empty or (ms is not None and not set(ms) <= set(t.model)):
            continue
        for target in RC.TARGETS:
            for sub in ("all", "native", "parallel"):
                for sig in ("all", *RC.DIFF_SIGNALS):
                    g = g0[(g0.target == target) & (g0.subset == sub) & ((g0.signal == sig) if sig != "all" else True)]
                    if g.empty:
                        continue
                    sig_ = g.p_boot < level
                    rows.append(dict(models=gname, target=target, subset=sub, signal=sig, n_cells=len(g),
                                     n_sig_drop=int((sig_ & (g["diff"] < 0)).sum()),
                                     n_sig_rise=int((sig_ & (g["diff"] > 0)).sum()),
                                     n_diff_negative=int((g["diff"] < 0).sum()),
                                     median_diff=float(g["diff"].median()),
                                     auc_lang_min=float(g.auc_lang.min()), auc_lang_max=float(g.auc_lang.max()),
                                     auc_en_min=float(g.auc_en.min()), auc_en_max=float(g.auc_en.max()),
                                     min_n_pos_lang=int(g.n_pos_lang.min()), n_boot=int(g.n_boot.max()),
                                     note="uncorrected for multiple comparisons"))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ item 2: guarantee under source shift
SHIFT_SETTINGS = [("full_lang", "gate_lang", "lang"), ("en_gate+lang_thr", "gate_en", "lang"),
                  ("pooled+mondrian", "gate_pooled", "lang"), ("lang_thr:max_entropy", "max_entropy", "lang"),
                  ("en_only", "gate_en", "en"), ("pooled+global", "gate_pooled", "global")]
ROWSETS = {"cal->test": ("cal", "test"),  # calibrate on source-subset cal rows, test on target-subset test rows
           "nontrain": ("nontrain", "nontrain")}  # all non-train rows of each subset (more positives, still unseen)


def _rows(d: pd.DataFrame, which: str) -> pd.DataFrame:
    return d[d.split != "train"] if which == "nontrain" else d[d.split == which]


def guarantee_shift(df: pd.DataFrame, alphas=ALPHAS, risk: str = "fnr", settings=SHIFT_SETTINGS) -> pd.DataFrame:
    d = labelled(df)
    settings = [x for x in settings if f"score__{x[1]}" in d]
    langs = [l for l in LANG_ORDER if l in set(d.lang)]
    rows = []
    for rs, (cal_part, test_part) in ROWSETS.items():
        for src, dst in (("native", "parallel"), ("parallel", "native")):
            cal = _rows(d[d.subset == src], cal_part)
            test = _rows(d[d.subset == dst], test_part)
            for a in alphas:
                for name, score, where in settings:
                    c_s = cal[cal[f"score__{score}"].notna()]
                    if where == "global":
                        tau_g = crc_threshold(c_s[f"score__{score}"], c_s["helps"], a, risk)
                    for l in langs:
                        cl = c_s[c_s.lang == ("en" if where == "en" else l)]
                        g = test[test.lang == l]
                        if g.empty or (where == "en" and cl.empty):
                            continue
                        tau = tau_g if where == "global" else crc_threshold(cl[f"score__{score}"], cl["helps"], a, risk)
                        sc = g[f"score__{score}"].to_numpy(float)
                        r = np.where(np.isnan(sc), np.inf, sc) > tau
                        o = outcome(g, r, score)
                        h = g["helps"].to_numpy(bool)
                        n_miss = int((~r[h]).sum())
                        p_ex = float(binomtest(n_miss, int(h.sum()), a, alternative="greater").pvalue) if h.any() else np.nan
                        n_cal_pos = int(c_s["helps"].sum()) if where == "global" else int(cl["helps"].sum())
                        rows.append(dict(rows=rs, direction=f"{src}->{dst}", lang=l, alpha=a, setting=name,
                                         score=score, threshold=where, tau=tau,
                                         n_cal=len(c_s) if where == "global" else len(cl), n_cal_pos=n_cal_pos,
                                         n_test=len(g), n_test_pos=int(h.sum()), n_missed=n_miss,
                                         miss=o["fnr"], budget=o["budget"], acc_in=o["acc_in"],
                                         acc_always=float(g.rag_in_acc.mean()), acc_never=float(g.cb_in_acc.mean()),
                                         within_alpha=bool(h.any() and o["fnr"] <= a + EPS),
                                         p_exceed_binom=p_ex, few_test_pos=bool(h.sum() < 10)))
    return pd.DataFrame(rows)


def shift_counts(t: pd.DataFrame) -> pd.DataFrame:
    if t.empty:
        return t
    rows = []
    for gname, ms in GROUPS.items():
        g0 = t if ms is None else t[t.model.isin(ms)]
        if g0.empty or (ms is not None and not set(ms) <= set(t.model)):
            continue
        for (rs, dr, st), g in g0.groupby(["rows", "direction", "setting"], sort=False):
            ok = g[g.n_test_pos > 0]
            ind = ok[ok.lang != "en"]
            rows.append(dict(models=gname, rows=rs, direction=dr, setting=st, n_cells=len(g),
                             n_cells_with_test_pos=len(ok), within_alpha=int(ok.within_alpha.sum()),
                             within_alpha_indic=int(ind.within_alpha.sum()), n_cells_indic=len(ind),
                             n_exceed_p05=int((ok.p_exceed_binom < .05).sum()),
                             n_cells_few_test_pos=int(g.few_test_pos.sum()),
                             test_pos_range=f"{int(g.n_test_pos.min())}-{int(g.n_test_pos.max())}",
                             cal_pos_range=f"{int(g.n_cal_pos.min())}-{int(g.n_cal_pos.max())}",
                             mean_miss=float(ok.miss.mean()), max_miss_minus_alpha=float((ok.miss - ok.alpha).max()),
                             mean_budget=float(g.budget.mean()), mean_acc=float(g.acc_in.mean())))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ item 3: Adaptive-RAG paired tests
def _ar_decisions(df: pd.DataFrame, alpha: float, risk: str, score: str = "base_adaptive_rag") -> dict:
    d = labelled(df)
    if f"score__{score}" not in d:
        return {}
    test, cal = d[d.split == "test"], d[d.split == "cal"]
    out = {}
    for l in X._langs(test):
        g, c = test[test.lang == l], cal[cal.lang == l]
        tau = crc_threshold(c[f"score__{score}"], c["helps"], alpha, risk)
        out[l] = (g, g[f"score__{score}"].to_numpy(float) > tau)
    return out


def adaptive_rag_tests(df: pd.DataFrame, decisions: dict, info: dict, alpha: float = 0.2, risk: str = "fnr",
                       n_boot: int = 1000) -> pd.DataFrame:
    """Same comparisons as experiments.baseline_tests (FLARE/DRAGIN), on the full test split of each language."""
    rows = []
    for l, (g, r) in _ar_decisions(df, alpha, risk).items():
        cb, rag = g.cb_in_acc.to_numpy(float), g.rag_in_acc.to_numpy(float)
        ac = np.where(r, rag, cb)
        alm = outcome(g, r, "base_adaptive_rag", info)["lm_calls"]
        comps = [("always_rag", rag, np.ones(len(g), bool), 1.0)]
        mr = _matched_topk(g["score__max_entropy"].to_numpy(float), int(r.sum()))
        comps.append(("max_entropy@matched_budget", np.where(mr, rag, cb), mr, 1 + mr.mean()))
        for st, lab in (("full_lang", f"LAG full_lang (alpha={alpha})"),
                        ("lang_thr:max_entropy", f"max_entropy lang_thr (alpha={alpha})")):
            dec = decisions.get((alpha, l, st))
            if dec is None:
                continue
            tid, corr, ret = dec
            pos = {i: j for j, i in enumerate(tid)}
            jj = [pos[i] for i in g.id]
            lm = (1 + X._uses_xling("gate_lang", info, l) + ret[jj].mean()) if st == "full_lang" else 1 + ret[jj].mean()
            comps.append((lab, corr[jj].astype(float), ret[jj], lm))
        for cname, cc, cret, clm in comps:
            pb, mc = paired_bootstrap(ac, cc, n_boot), mcnemar(ac, cc)
            rows.append(dict(lang=l, baseline="adaptive_rag", comparator=cname, n=len(g), alpha=alpha,
                             baseline_acc=float(ac.mean()), comparator_acc=float(np.mean(cc)), acc_diff=pb["diff"],
                             acc_lo=pb["lo"], acc_hi=pb["hi"], p_boot=pb["p"], n_boot=n_boot,
                             mcnemar_baseline_only=mc["a_only"], mcnemar_comparator_only=mc["b_only"],
                             mcnemar_p=mc["p"], baseline_retr_rate=float(r.mean()),
                             comparator_retr_rate=float(np.mean(cret)), baseline_lm_calls=float(alm),
                             comparator_lm_calls=float(clm), id_set="full test split"))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ item 4: key p-values at 10k
def _ar_budget_auc_diff(df: pd.DataFrame, n_boot: int, seed: int = SEED, score: str = "base_adaptive_rag"):
    d = labelled(df)
    if f"score__{score}" not in d:
        return pd.DataFrame()
    test = d[d.split == "test"]
    rows = []
    rng = np.random.default_rng(seed)
    for l in X._langs(test):
        g = test[test.lang == l]
        s, me = g[f"score__{score}"].to_numpy(float), g["score__max_entropy"].to_numpy(float)
        cb, rag = g.cb_in_acc.to_numpy(float), g.rag_in_acc.to_numpy(float)
        n = len(g)
        bs = np.array([curve_auc(cb[i], rag[i], s[i]) - curve_auc(cb[i], rag[i], me[i]) for i in rng.integers(0, n, (n_boot, n))])
        rows.append(dict(lang=l, estimate=curve_auc(cb, rag, s) - curve_auc(cb, rag, me), p=_p(bs),
                         lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975))))
    return pd.DataFrame(rows)


def pvalues_10k(df, decisions, brows, info, n_boot: int = N_BOOT_10K, seed: int = SEED, alpha: float = 0.2,
                risk: str = "fnr", rq1_10k: pd.DataFrame | None = None) -> pd.DataFrame:
    """Each test run twice with the code of the published tables: n_boot=1000 (as in the tables) and n_boot=10,000
    (same seed). McNemar p-values are exact and not listed."""
    out = []
    p1, p10 = X.paired_tests(decisions, 1000), X.paired_tests(decisions, n_boot)
    if not p1.empty:
        m = p1.merge(p10[["alpha", "lang", "a", "b", "acc_p_boot", "acc_lo", "acc_hi"]], on=["alpha", "lang", "a", "b"],
                     suffixes=("_1k", "_10k"))
        out.append(pd.DataFrame(dict(test="paired_tests (acc diff)", lang=m.lang, alpha=m.alpha, a=m.a, b=m.b,
                                     estimate=m.acc_diff, lo_10k=m.acc_lo_10k, hi_10k=m.acc_hi_10k,
                                     p_1k=m.acc_p_boot_1k, p_10k=m.acc_p_boot_10k)))
    a1, a10 = X.paired_auc_tests(df, 1000, seed), X.paired_auc_tests(df, n_boot, seed)
    if not a1.empty:
        m = a1.merge(a10[["lang", "a", "b", "p_boot", "lo", "hi"]], on=["lang", "a", "b"], suffixes=("_1k", "_10k"))
        out.append(pd.DataFrame(dict(test="paired_auc_tests (budget-AUC diff)", lang=m.lang, alpha=np.nan, a=m.a, b=m.b,
                                     estimate=m.auc_diff, lo_10k=m.lo_10k, hi_10k=m.hi_10k, p_1k=m.p_boot_1k,
                                     p_10k=m.p_boot_10k)))
    b1, b10 = X.baseline_tests(df, brows, decisions, info, alpha, 1000), X.baseline_tests(df, brows, decisions, info, alpha, n_boot)
    if not b1.empty:
        m = b1.merge(b10[["lang", "baseline", "comparator", "p_boot", "acc_lo", "acc_hi"]],
                     on=["lang", "baseline", "comparator"], suffixes=("_1k", "_10k"))
        out.append(pd.DataFrame(dict(test="baseline_tests (acc diff)", lang=m.lang, alpha=alpha, a=m.baseline,
                                     b=m.comparator, estimate=m.acc_diff, lo_10k=m.acc_lo_10k, hi_10k=m.acc_hi_10k,
                                     p_1k=m.p_boot_1k, p_10k=m.p_boot_10k)))
    r1, r10 = adaptive_rag_tests(df, decisions, info, alpha, risk, 1000), adaptive_rag_tests(df, decisions, info, alpha, risk, n_boot)
    if not r1.empty:
        m = r1.merge(r10[["lang", "comparator", "p_boot", "acc_lo", "acc_hi"]], on=["lang", "comparator"], suffixes=("_1k", "_10k"))
        out.append(pd.DataFrame(dict(test="adaptive_rag_tests (acc diff)", lang=m.lang, alpha=alpha, a="adaptive_rag",
                                     b=m.comparator, estimate=m.acc_diff, lo_10k=m.acc_lo_10k, hi_10k=m.acc_hi_10k,
                                     p_1k=m.p_boot_1k, p_10k=m.p_boot_10k)))
    d1, d10 = _ar_budget_auc_diff(df, 1000, seed), _ar_budget_auc_diff(df, n_boot, seed)
    if not d1.empty:
        m = d1.merge(d10, on="lang", suffixes=("_1k", "_10k"))
        out.append(pd.DataFrame(dict(test="adaptive_rag budget-AUC diff vs max entropy", lang=m.lang, alpha=np.nan,
                                     a="base_adaptive_rag", b="max_entropy", estimate=m.estimate_1k, lo_10k=m.lo_10k,
                                     hi_10k=m.hi_10k, p_1k=m.p_1k, p_10k=m.p_10k)))
    if rq1_10k is not None and not rq1_10k.empty:
        r1k = RC.diff_table(df, 1000, seed)
        m = r1k.merge(rq1_10k[["subset", "signal", "target", "lang", "p_boot", "lo", "hi"]],
                      on=["subset", "signal", "target", "lang"], suffixes=("_1k", "_10k"))
        out.append(pd.DataFrame(dict(test="rq1_diff (AUC Indic - English) " + m.target + " / " + m.subset, lang=m.lang,
                                     alpha=np.nan, a=m.signal, b="en", estimate=m["diff"], lo_10k=m.lo_10k,
                                     hi_10k=m.hi_10k, p_1k=m.p_boot_1k, p_10k=m.p_boot_10k)))
    t = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    if not t.empty:
        t["n_boot_10k"] = n_boot
        t["sig_changes_at_05"] = (t.p_1k < .05) != (t.p_10k < .05)
    return t


# ------------------------------------------------------------------ item 5: near-duplicate sensitivity
def dup_drop_ids(pairs, df: pd.DataFrame) -> set:
    split = dict(zip(df.id, df.split))
    drop = set()
    for a, b in pairs:
        for x in (a, b):
            if x in split and split[x] != "train":
                drop.add(x)
    return drop


def _rq1_points(df: pd.DataFrame, langs, n_boot: int, seed: int = SEED) -> pd.DataFrame:
    d = labelled(df)
    rows = []
    for m in [m for m in RQ1_METHODS if f"score__{m}" in d]:
        ev = d[d.split != "train"] if X._trained(m) else d
        for l in langs:
            g = ev[(ev.lang == l) & ev[f"score__{m}"].notna()]
            for target in ("helps", "cb_wrong"):
                y, s = g[target].to_numpy(float), g[f"score__{m}"].to_numpy(float)
                bs = boot_auc(y, s, np.random.default_rng(seed).integers(0, len(y), (n_boot, len(y))))
                bs = bs[~np.isnan(bs)]
                rows.append(dict(lang=l, metric=f"rq1_auc:{target}", method=m, n=len(g), value=RC.fast_auc(y, s),
                                 lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975))))
    return pd.DataFrame(rows)


def _settings_points(df: pd.DataFrame, info: dict, langs, alpha: float, risk: str) -> pd.DataFrame:
    st, _ = X.settings_table(df, info, (alpha,), risk)
    st = st[st.lang.isin(langs)]
    rows = []
    for x in st.itertuples():
        for k in ("acc_in", "budget", "fnr"):
            rows.append(dict(lang=x.lang, metric=f"settings@{alpha}:{k}", method=x.setting, n=x.n_test,
                             value=getattr(x, k), lo=np.nan, hi=np.nan))
    return pd.DataFrame(rows)


def dedup_sensitivity(df: pd.DataFrame, info: dict, alpha: float = 0.2, risk: str = "fnr", n_boot: int = 1000,
                      seed: int = SEED) -> pd.DataFrame:
    """Gates/probe are trained on train rows only and every dropped id is a cal/test row, so dropping after scoring
    equals rerunning without them. Main = same code on the full frame (reproduces settings.csv / rq1_auc.csv)."""
    out = []
    for vname, pairs in (("core 6 pairs (te 4, bn 2)", DUP_CORE), ("extended 10 pairs", DUP_CORE + DUP_EXTRA)):
        drop = dup_drop_ids(pairs, df)
        langs = sorted({i.split("-")[0] for i in drop}, key=LANG_ORDER.index)
        if not drop:
            continue
        dd = df[~df.id.isin(drop)]
        for f in (lambda x: _rq1_points(x, langs, n_boot, seed), lambda x: _settings_points(x, info, langs, alpha, risk)):
            a, b = f(df), f(dd)
            m = a.merge(b, on=["lang", "metric", "method"], suffixes=("_main", "_dedup"))
            m = m.assign(variant=vname, dropped_ids=";".join(sorted(i for i in drop)),
                         n_dropped_lang=[sum(i.startswith(l + "-") for i in drop) for l in m.lang],
                         diff=m.value_dedup - m.value_main)
            out.append(m)
    if not out:
        return pd.DataFrame()
    t = pd.concat(out, ignore_index=True)
    return t[["variant", "lang", "metric", "method", "n_main", "n_dedup", "n_dropped_lang", "value_main", "value_dedup",
              "diff", "lo_dedup", "hi_dedup", "dropped_ids"]]


# ------------------------------------------------------------------ item 6: accuracy by subset
def accuracy_by_subset(df: pd.DataFrame, n_boot: int = 1000) -> pd.DataFrame:
    rows = []
    for l in [l for l in LANG_ORDER if l in set(df.lang)]:
        for sub in ("all", "native", "parallel"):
            for split in ("all", "test"):
                g = df[df.lang == l]
                g = g if sub == "all" else g[g.subset == sub]
                g = g if split == "all" else g[g.split == split]
                for p, col, gold in (("cb", "cb_in_acc", "language gold (+en aliases, script-robust)"),
                                     ("rag", "rag_in_acc", "language gold (+en aliases, script-robust)"),
                                     ("tr", "tr_in_acc", "English gold (human; MT soft gold on native)"),
                                     ("tr_no_mt", "tr_in_acc_no_mt", "English gold, human only")):
                    if col not in g or g[col].isna().all():
                        continue
                    v = g[col].dropna().to_numpy(float)
                    pt, lo, hi = bootstrap_ci(np.mean, v, n_boot=n_boot)
                    rows.append(dict(lang=l, subset=sub, split=split, pass_=p, gold=gold if l != "en" else "English gold",
                                     n=len(v), in_acc=pt, lo=lo, hi=hi))
    return pd.DataFrame(rows).rename(columns={"pass_": "pass"})


# ------------------------------------------------------------------ driver
def compute(model: str, df: pd.DataFrame, info: dict, brows: dict, decisions: dict, alphas=ALPHAS, risk: str = "fnr",
            n_boot: int = 1000, n_boot_10k: int = N_BOOT_10K, seed: int = SEED) -> dict:
    T = {"accuracy_by_subset": _with_model(accuracy_by_subset(df, n_boot), model)}
    if "label" not in df or df["label"].isna().all():
        return T
    rd = rq1_diff_all(df, n_boot_10k, seed)
    T["rq1_diff_all"] = _with_model(rd, model)
    T["guarantee_shift"] = _with_model(guarantee_shift(df, alphas, risk), model)
    T["adaptive_rag_tests"] = _with_model(adaptive_rag_tests(df, decisions, info, 0.2, risk, n_boot), model)
    T["pvalues_10k"] = _with_model(pvalues_10k(df, decisions, brows, info, n_boot_10k, seed, 0.2, risk, rd), model)
    T["dedup_sensitivity"] = _with_model(dedup_sensitivity(df, info, 0.2, risk, n_boot, seed), model)
    return T


def write_tables(parts: list[dict], tdir: Path):
    names = ["rq1_diff_all", "guarantee_shift", "adaptive_rag_tests", "pvalues_10k", "dedup_sensitivity",
             "accuracy_by_subset"]
    cat = {n: pd.concat([p[n] for p in parts if n in p and not p[n].empty], ignore_index=True)
           if any(n in p and not p[n].empty for p in parts) else pd.DataFrame() for n in names}
    caps = dict(rq1_diff_all="AUC(Indic) minus AUC(English), both targets, 10,000 bootstrap resamples",
                guarantee_shift="Per-language thresholds calibrated on one question source, tested on the other",
                adaptive_rag_tests="Adaptive-RAG classifier paired tests (test split, alpha=0.2)",
                pvalues_10k="Bootstrap p-values with 1,000 and 10,000 resamples",
                dedup_sensitivity="Sensitivity to near-duplicate cross-split native questions",
                accuracy_by_subset="In-Accuracy by language and question subset")
    for n, t in cat.items():
        if not t.empty:
            write(t, tdir, n, caption=caps[n])
    if not cat["rq1_diff_all"].empty:
        write(rq1_diff_summary(cat["rq1_diff_all"]), tdir, "rq1_diff_summary",
              caption="Significant Indic-English AUC drops (p<.05, uncorrected) out of model x language x signal cells")
    if not cat["guarantee_shift"].empty:
        write(shift_counts(cat["guarantee_shift"]), tdir, "guarantee_shift_counts",
              caption="Cells within alpha when calibration and test questions come from different sources")
    return cat


def main(argv=None):
    from analysis import offline_baselines as OB
    from analysis.frames import add_common_args, scored_frame
    from analysis.load import discover, read_jsonl
    from src import evaluate
    ap = add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--n-boot-10k", type=int, default=N_BOOT_10K)
    ap.add_argument("--risk", default="fnr")
    args = ap.parse_args(argv)
    np.seterr(all="ignore")
    evaluate.configure(script_robust=not args.strict_match, accept_en_aliases=not args.no_en_aliases)
    parts = []
    for m in args.models or list(discover(Path(args.results))):
        print(f"[{m}] loading + scoring (with ablations, as make_all)")
        df, info = scored_frame(Path(args.results), Path(args.data), m, Path(args.out) / "cache", args.seed,
                                args.label_metric, args.gold_filter, Path(args.hits_dir), args.embed_model, ablations=True)
        if not info:
            parts.append({"accuracy_by_subset": _with_model(accuracy_by_subset(df, args.n_boot), m)})
            continue
        df, binfo = OB.add_scores(df, Path(args.hits_dir), True, Path(args.out) / "cache", args.seed)
        info.update(binfo)
        brows = {(ld.name, f.stem[len("baseline_"):]): read_jsonl(f)
                 for ld in (Path(args.results) / m).iterdir() if ld.is_dir() for f in ld.glob("baseline_*.jsonl")}
        _, dec = X.settings_table(df, info, ALPHAS, args.risk)
        parts.append(compute(m, df, info, brows, dec, ALPHAS, args.risk, args.n_boot, args.n_boot_10k, args.seed))
    write_tables(parts, Path(args.out) / "tables")


if __name__ == "__main__":
    main()
