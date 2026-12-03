"""Referee-report analyses (REFEREE_REPORT.md, Majors 1-6, Minors 1/4/5). Offline, CPU only, no LLM.

    python -m analysis.referee --results results --out analysis [--models ...] [--n-boot-10k 10000]

Writes into {out}/tables:
  rq1_decomposition.csv     gain AUC split into helps-vs-useless (within closed-book-wrong) and helps-vs-correct
                            components, per model x lang x signal x subset, 95% CIs; Indic-English difference of the
                            within-error AUC (10k independent bootstrap, Holm within family); composition share of the
                            all-rows gain-AUC gap (Indic components re-mixed at English's correct/useless share).
                            p_all / p_all_holm are taken from rq1_diff_all.csv (one p-value per contrast; see
                            canonical_p_all).
  holm_summary.csv          significant tests before/after Holm correction per test family; p_holm columns are added
                            to rq1_diff_all, paired_tests, paired_auc_tests, baseline_tests, adaptive_rag_tests (.csv).
  equivalence.csv           TOST (margins .01, .02) for LAG vs max entropy: budget-curve AUC and accuracy at the
                            budget LAG chooses (alpha=.2); plus LAG vs LAG without the cross-lingual family.
  rq2_resplit_diff.csv      per-re-split accuracy/budget/miss differences between settings (1,000 re-splits, same
                            draws as guarantee_resplit.csv).
  policy_ranking.csv        settings ranked by mean re-split accuracy among those with mean miss <= alpha, with
                            budget, LM calls and latency (latency.csv, original test split).
  guarantee_shift_matched.csv  native<->parallel shift at matched budget (top-k of the other gate), hurts rate, and a
                            Mondrian-by-(language x source) calibration variant over 1,000 re-splits.
  answer_length.csv         helps/hurts and RQ1 AUCs by shortest-gold token count (1, 2, >=3) and a sensitivity
                            rerun of RQ1 / full_lang (alpha=.2) without >=3-token gold items.
  answer_length_within.csv  within-error (helps vs useless) and all-rows gain AUC, Indic - English, 10k bootstrap as
                            rq1_diff_all, Holm per cut x target x subset; cuts: none, drop >=3-token gold, drop >=2;
                            plus full_lang miss/budget at alpha=.2 refit on the cut rows.
  probe_targets.csv         English probe trained on helps vs trained on closed-book wrong, AUC for both targets.
  retriever_robustness.csv  only if results/{model}/{lang}/rag_dense.jsonl or rag_xret.jsonl exist: gain labels from
                            that pass vs BM25 on the same rows (skipped with a status row if incomplete).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from analysis import guarantee as G
from analysis.experiments import ALPHAS, _matched_topk, curve_auc, labelled, outcome
from analysis.load import LANG_ORDER
from analysis.review2 import N_BOOT_10K, _p, _with_model
from analysis.rq1_confound import DIFF_SIGNALS, fast_auc
from analysis.tables import write
from src.conformal import crc_threshold

SEED = 13
EPS = 1e-9
MAIN_MODELS = ("qwen2.5-7b", "llama3.1-8b")


def _langs(d):
    return [l for l in LANG_ORDER if l in set(d.lang)]


def _group(model: str) -> str:
    return "7B+8B" if model in MAIN_MODELS else model


# ------------------------------------------------------------------ Holm
def holm(p) -> np.ndarray:
    """Holm step-down adjusted p-values (NaN kept as NaN)."""
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    if not len(ok):
        return out
    order = ok[np.argsort(p[ok], kind="stable")]
    m = len(order)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[order])
    out[order] = np.minimum(adj, 1.0)
    return out


def add_holm(t: pd.DataFrame, family: list[str], p_cols: list[str]) -> pd.DataFrame:
    """Adds {p}_holm per p column; family = columns defining the family (+ model group 7B+8B vs others)."""
    t = t.drop(columns=[c for c in t.columns if c.endswith("_holm") or c == "holm_family"])
    if t.empty:
        return t
    fam = t[family].astype(str).agg("|".join, axis=1)
    if "model" in t:
        fam = t["model"].map(_group) + "|" + fam
    t = t.assign(holm_family=fam)
    for c in p_cols:
        t[f"{c}_holm"] = np.nan
        for _, idx in t.groupby("holm_family").groups.items():
            t.loc[idx, f"{c}_holm"] = holm(t.loc[idx, c].to_numpy(float))
    return t


# table -> (family columns, p columns). Families never mix model groups (7B+8B vs 1.5B).
HOLM_TABLES = {"rq1_diff_all": (["target", "subset"], ["p_boot"]),
               "paired_tests": (["alpha", "a", "b"], ["acc_p_boot", "mcnemar_p"]),
               "paired_auc_tests": (["a", "b"], ["p_boot"]),
               "baseline_tests": (["baseline", "comparator"], ["p_boot", "mcnemar_p"]),
               "adaptive_rag_tests": (["comparator"], ["p_boot", "mcnemar_p"])}


def holm_tables(tdir: Path, level: float = 0.05) -> pd.DataFrame:
    """Adds p_holm columns to the CSVs in tdir (CSV only; .tex views untouched) and returns the summary."""
    rows = []
    for name, (fam, pcols) in HOLM_TABLES.items():
        f = Path(tdir) / f"{name}.csv"
        if not f.exists():
            continue
        t = add_holm(pd.read_csv(f), fam, pcols)
        t.to_csv(f, index=False)
        for key, g in t.groupby("holm_family", sort=False):
            for c in pcols:
                raw, adj = g[c] < level, g[f"{c}_holm"] < level
                dcol = next((x for x in ("diff", "acc_diff", "auc_diff") if x in g), None)
                r = dict(table=name, family=key, p_column=c, n_tests=int(g[c].notna().sum()),
                         n_sig_raw=int(raw.sum()), n_sig_holm=int(adj.sum()),
                         min_p_raw=float(g[c].min()), min_p_holm=float(g[f"{c}_holm"].min()))
                if dcol:
                    r.update(n_sig_raw_neg=int((raw & (g[dcol] < 0)).sum()), n_sig_raw_pos=int((raw & (g[dcol] > 0)).sum()),
                             n_sig_holm_neg=int((adj & (g[dcol] < 0)).sum()), n_sig_holm_pos=int((adj & (g[dcol] > 0)).sum()))
                rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 1. RQ1 decomposition
def _boot_auc_masked(pos: np.ndarray, neg: np.ndarray, s: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """AUC(pos vs neg) on each bootstrap resample (rows idx); rows in neither group are ignored."""
    P, N = pos[idx], neg[idx]
    S = np.where(P | N, s[idx], np.nan)
    R = rankdata(S, axis=1, nan_policy="omit")
    n1, n0 = P.sum(1).astype(float), N.sum(1).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((n1 > 0) & (n0 > 0), (np.nansum(np.where(P, R, 0), 1) - n1 * (n1 + 1) / 2) / (n1 * n0), np.nan)


def _pt_auc(pos, neg, s):
    m = pos | neg
    return fast_auc(pos[m].astype(float), s[m]) if pos[m].any() and neg[m].any() else np.nan


def boot_ci_auc(y, s, n_boot: int = 1000, seed: int = SEED):
    """(AUC, 2.5%, 97.5%) with the vectorised bootstrap (rows resampled; NaN pairs dropped first)."""
    from analysis.review2 import boot_auc
    y, s = np.asarray(y, float), np.asarray(s, float)
    m = ~(np.isnan(y) | np.isnan(s))
    y, s = y[m], s[m]
    if len(y) < 2 or len(np.unique(y)) < 2:
        return np.nan, np.nan, np.nan
    bs = boot_auc(y, s, np.random.default_rng(seed).integers(0, len(y), (n_boot, len(y))))
    return fast_auc(y, s), _q(bs, .025), _q(bs, .975)


def _q(v, a):
    v = v[~np.isnan(v)]
    return float(np.quantile(v, a)) if len(v) else np.nan


def rq1_decomposition(df: pd.DataFrame, n_boot: int = N_BOOT_10K, seed: int = SEED, signals=DIFF_SIGNALS) -> pd.DataFrame:
    """Negatives of 'helps' are correct closed-book answers (wasted+hurts) and useless rows, so exactly
    AUC_all = w * AUC(helps vs correct) + (1-w) * AUC(helps vs useless), w = n_correct / (n_correct + n_useless).
    std_at_en_mix re-mixes a language's two components with English's w; composition part = AUC_all - std."""
    d = labelled(df)
    rows = []
    for sub in ("all", "native", "parallel"):
        ds = d if sub == "all" else d[d.subset == sub]
        for sig in [s for s in signals if f"score__{s}" in d]:
            B = {}
            for k, l in enumerate(_langs(ds)):
                g = ds[(ds.lang == l) & ds[f"score__{sig}"].notna()]
                if g.empty:
                    continue
                s = g[f"score__{sig}"].to_numpy(float)
                pos = g.helps.to_numpy(bool)
                corr = (g.cb_wrong == 0).to_numpy()
                usel = (g.label == "useless").to_numpy()
                idx = np.random.default_rng(seed + k).integers(0, len(g), (n_boot, len(g)))
                b_all = _boot_auc_masked(pos, ~pos, s, idx)
                b_hu = _boot_auc_masked(pos, usel, s, idx)
                b_hc = _boot_auc_masked(pos, corr, s, idx)
                w = corr.sum() / max(1, corr.sum() + usel.sum())
                w_b = corr[idx].sum(1) / np.maximum(1, corr[idx].sum(1) + usel[idx].sum(1))
                B[l] = dict(all=_pt_auc(pos, ~pos, s), hu=_pt_auc(pos, usel, s), hc=_pt_auc(pos, corr, s), w=w,
                            b_all=b_all, b_hu=b_hu, b_hc=b_hc, w_b=w_b,
                            n=len(g), n_helps=int(pos.sum()), n_useless=int(usel.sum()), n_correct=int(corr.sum()),
                            cb_acc=float(g.cb_in_acc.mean()))
            for l, v in B.items():
                r = dict(subset=sub, signal=sig, lang=l, n=v["n"], n_helps=v["n_helps"], n_useless=v["n_useless"],
                         n_correct=v["n_correct"], cb_acc=v["cb_acc"], w_correct=v["w"],
                         auc_all=v["all"], auc_all_lo=_q(v["b_all"], .025), auc_all_hi=_q(v["b_all"], .975),
                         auc_within_err=v["hu"], within_lo=_q(v["b_hu"], .025), within_hi=_q(v["b_hu"], .975),
                         auc_helps_vs_correct=v["hc"], hvc_lo=_q(v["b_hc"], .025), hvc_hi=_q(v["b_hc"], .975),
                         n_boot=n_boot)
                if l != "en" and "en" in B:
                    e = B["en"]
                    std = e["w"] * v["hc"] + (1 - e["w"]) * v["hu"]
                    bstd = e["w_b"] * v["b_hc"] + (1 - e["w_b"]) * v["b_hu"]
                    dw = v["b_hu"] - e["b_hu"]
                    ds_ = bstd - e["b_all"]
                    gap = v["all"] - e["all"]
                    r.update(diff_within=v["hu"] - e["hu"], diff_within_lo=_q(dw, .025), diff_within_hi=_q(dw, .975),
                             p_within=_p(dw), diff_hvc=v["hc"] - e["hc"], p_hvc=_p(v["b_hc"] - e["b_hc"]),
                             diff_all=gap, p_all=_p(v["b_all"] - e["b_all"]),
                             auc_std_at_en_mix=std, diff_std=std - e["all"], diff_std_lo=_q(ds_, .025),
                             diff_std_hi=_q(ds_, .975), p_std=_p(ds_), composition_part=v["all"] - std,
                             composition_share_of_gap=(v["all"] - std) / gap if abs(gap) > 1e-9 else np.nan)
                rows.append(r)
    return pd.DataFrame(rows)


def decomposition_holm(t: pd.DataFrame) -> pd.DataFrame:
    if t.empty or "p_within" not in t:
        return t
    t = t.copy()
    for c in ("p_within", "p_all", "p_std"):
        t[f"{c}_holm"] = np.nan
        sel = t.lang != "en"
        fam = t.loc[sel, "model"].map(_group) + "|" + t.loc[sel, "subset"]
        for _, idx in fam.groupby(fam).groups.items():
            t.loc[idx, f"{c}_holm"] = holm(t.loc[idx, c].to_numpy(float))
    return t


# ------------------------------------------------------------------ 3. equivalence (TOST)
def _tost(d0: float, bs: np.ndarray, margin: float) -> dict:
    """Bootstrap TOST: p = max(P*(d <= -m), P*(d >= m)) using the percentile bootstrap distribution;
    equivalence at 5% <=> the 90% percentile CI lies inside (-m, m)."""
    bs = bs[~np.isnan(bs)]
    p_lo, p_hi = float((bs <= -margin).mean()), float((bs >= margin).mean())
    return dict(p_tost=max(p_lo, p_hi), equivalent=bool(max(p_lo, p_hi) < 0.05))


def equivalence(df: pd.DataFrame, decisions: dict, n_boot: int = 1000, seed: int = SEED, alpha: float = 0.2,
                margins=(0.02, 0.01)) -> pd.DataFrame:
    d = labelled(df)
    test = d[d.split == "test"]
    rows = []
    for k, l in enumerate(_langs(test)):
        g = test[test.lang == l]
        n = len(g)
        cb, rag = g.cb_in_acc.to_numpy(float), g.rag_in_acc.to_numpy(float)
        idx = np.random.default_rng(seed).integers(0, n, (n_boot, n))
        comps = [("budget_auc", "gate_lang", "max_entropy"), ("budget_auc", "gate_lang", "gate_lang_no_xling"),
                 ("budget_auc", "gate_en", "max_entropy")]
        for kind, a, b in comps:
            if f"score__{a}" not in g or f"score__{b}" not in g or g[[f"score__{a}", f"score__{b}"]].isna().any().any():
                continue
            sa, sb = g[f"score__{a}"].to_numpy(float), g[f"score__{b}"].to_numpy(float)
            d0 = curve_auc(cb, rag, sa) - curve_auc(cb, rag, sb)
            bs = np.array([curve_auc(cb[i], rag[i], sa[i]) - curve_auc(cb[i], rag[i], sb[i]) for i in idx])
            rows.append(_eq_row(l, kind, a, b, n, d0, bs, margins))
        dec = decisions.get((alpha, l, "full_lang"))
        if dec is not None and "score__max_entropy" in g:
            ids, corr, ret = dec
            pos = {i: j for j, i in enumerate(g.id)}
            jj = np.array([pos[i] for i in ids])
            gg = g.iloc[jj]
            me = _matched_topk(gg["score__max_entropy"].to_numpy(float), int(ret.sum()))
            cme = np.where(me, gg.rag_in_acc.to_numpy(float), gg.cb_in_acc.to_numpy(float))
            dd = corr.astype(float) - cme
            bs = dd[idx].mean(1)
            r = _eq_row(l, f"acc@LAG_budget(alpha={alpha})", "full_lang", "max_entropy@matched", n, float(dd.mean()), bs,
                        margins)
            r.update(budget=float(ret.mean()), acc_a=float(corr.mean()), acc_b=float(cme.mean()))
            rows.append(r)
    return pd.DataFrame(rows)


def _eq_row(l, kind, a, b, n, d0, bs, margins):
    v = bs[~np.isnan(bs)]
    sd = float(v.std())
    r = dict(lang=l, quantity=kind, a=a, b=b, n=n, diff=d0, lo95=_q(v, .025), hi95=_q(v, .975), lo90=_q(v, .05),
             hi90=_q(v, .95), boot_sd=sd, mdd_80power=2.8 * sd, p_diff=_p(bs))
    for m in margins:
        t = _tost(d0, bs, m)
        r[f"p_tost_{m:.2f}"], r[f"equiv_{m:.2f}"] = t["p_tost"], t["equivalent"]
    return r


# ------------------------------------------------------------------ 4. RQ2 re-split differences + policy ranking
RANK_SETTINGS = G.SETTINGS + [("lang_thr:mean_entropy", "mean_entropy", "lang"), ("en_thr:mean_entropy", "mean_entropy", "en"),
                              ("lang_thr:perplexity", "perplexity", "lang"), ("en_thr:perplexity", "perplexity", "en")]
DIFF_PAIRS = [("en_gate+lang_thr", "en_only"), ("full_lang", "en_only"), ("full_lang", "en_gate+lang_thr"),
              ("lang_thr:max_entropy", "en_thr:max_entropy"), ("full_lang", "lang_thr:max_entropy")]


def resplit_draws(df: pd.DataFrame, alphas=ALPHAS, reps: int = G.REPS, seed: int = SEED, risk: str = "fnr",
                  settings=RANK_SETTINGS):
    """Same partitions as guarantee.resplit_table (same seed and RNG calls). Returns
    {(setting, lang, alpha): array reps x (fnr, budget, acc, n_test_helps)}."""
    settings = [x for x in settings if f"score__{x[1]}" in df]
    A = G._arrays(df, sorted({s for _, s, _ in settings}))
    rng = np.random.default_rng(seed)
    out = {}
    for _ in range(reps):
        cal_idx = {}
        for l in A:
            m = np.zeros(len(A[l]["helps"]), bool)
            m[rng.permutation(len(m))[:A[l]["n_cal"]]] = True
            cal_idx[l] = m
        for k, v in G._evaluate(A, cal_idx, alphas, settings, risk).items():
            out.setdefault(k, []).append(v)
        for l in A:  # always / never on the same test parts
            te = ~cal_idx[l]
            h = A[l]["helps"][te]
            for a in alphas:
                out.setdefault(("always", l, a), []).append((0.0 if h.any() else np.nan, 1.0, A[l]["rag"][te].mean(), h.sum()))
                out.setdefault(("never", l, a), []).append((1.0 if h.any() else np.nan, 0.0, A[l]["cb"][te].mean(), h.sum()))
    return {k: np.array(v, float) for k, v in out.items()}


def rq2_resplit_diff(draws: dict, pairs=DIFF_PAIRS, alpha: float = 0.2) -> pd.DataFrame:
    rows = []
    langs = sorted({l for (_, l, a) in draws if a == alpha}, key=LANG_ORDER.index)
    for a_, b_ in pairs:
        for l in langs:
            if (a_, l, alpha) not in draws or (b_, l, alpha) not in draws:
                continue
            A, B = draws[(a_, l, alpha)], draws[(b_, l, alpha)]
            r = dict(lang=l, alpha=alpha, a=a_, b=b_, n_resplits=len(A))
            for j, q in enumerate(("fnr", "budget", "acc")):
                dd = A[:, j] - B[:, j]
                dd = dd[~np.isnan(dd)]
                r.update({f"{q}_diff_mean": float(dd.mean()), f"{q}_diff_sd": float(dd.std()),
                          f"{q}_diff_q025": _q(dd, .025), f"{q}_diff_q975": _q(dd, .975)})
                if q == "acc":
                    r.update(frac_acc_diff_pos=float((dd > 0).mean()), frac_acc_diff_neg=float((dd < 0).mean()))
            rows.append(r)
    return pd.DataFrame(rows)


def policy_ranking(draws_by_model: dict, latency: pd.DataFrame | None, alpha: float = 0.2) -> pd.DataFrame:
    rows = []
    for model, draws in draws_by_model.items():
        for (s, l, a), v in draws.items():
            if a != alpha:
                continue
            f = v[:, 0][~np.isnan(v[:, 0])]
            rows.append(dict(model=model, lang=l, alpha=a, setting=s, acc_mean=float(v[:, 2].mean()),
                             acc_sd=float(v[:, 2].std()), fnr_mean=float(f.mean()) if len(f) else np.nan,
                             budget_mean=float(v[:, 1].mean()),
                             compliant=bool(len(f) and f.mean() <= alpha + EPS)))
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    if latency is not None and not latency.empty:
        lt = latency[latency.id_set == "test"]
        alw = lt[lt.method == "always"].set_index(["model", "lang"])["latency_s"]
        lt = lt.assign(latency_ratio_vs_always=[x.latency_s / alw.get((x.model, x.lang), np.nan) for x in lt.itertuples()])
        t = t.merge(lt[["model", "lang", "method", "latency_s", "latency_ratio_vs_always", "lm_calls"]]
                    .rename(columns={"method": "setting", "latency_s": "latency_s_test_split",
                                     "lm_calls": "lm_calls_test_split"}), on=["model", "lang", "setting"], how="left")
    t["rank_among_compliant"] = np.nan
    for _, idx in t.groupby(["model", "lang"]).groups.items():
        c = t.loc[idx]
        c = c[c.compliant]
        t.loc[c.index, "rank_among_compliant"] = c.acc_mean.rank(ascending=False, method="min")
    t["scope"] = "cell"
    agg = []
    for gname, ms, langs in [("7B+8B", MAIN_MODELS, None), ("7B+8B", MAIN_MODELS, ("hi", "te", "bn"))]:
        g0 = t[t.model.isin(ms) & (t.lang.isin(langs) if langs else True)]
        for s, g in g0.groupby("setting"):
            agg.append(dict(model=gname, lang="indic" if langs else "all", alpha=alpha, setting=s, scope="mean over cells",
                            n_cells=len(g), n_compliant=int(g.compliant.sum()), acc_mean=g.acc_mean.mean(),
                            fnr_mean=g.fnr_mean.mean(), budget_mean=g.budget_mean.mean(),
                            compliant=bool(g.compliant.all()),
                            latency_ratio_vs_always=g.get("latency_ratio_vs_always", pd.Series(dtype=float)).mean(),
                            latency_ratio_min=g.get("latency_ratio_vs_always", pd.Series(dtype=float)).min(),
                            latency_ratio_max=g.get("latency_ratio_vs_always", pd.Series(dtype=float)).max(),
                            lm_calls_test_split=g.get("lm_calls_test_split", pd.Series(dtype=float)).mean()))
    a = pd.DataFrame(agg)
    if not a.empty:
        a["rank_among_compliant"] = np.nan
        for _, idx in a.groupby(["model", "lang"]).groups.items():
            c = a.loc[idx]
            c = c[c.compliant]
            a.loc[c.index, "rank_among_compliant"] = c.acc_mean.rank(ascending=False, method="min")
    return pd.concat([a, t], ignore_index=True).sort_values(["scope", "model", "lang", "rank_among_compliant", "acc_mean"],
                                                            ascending=[False, True, True, True, False], kind="stable")


# ------------------------------------------------------------------ 5. shift at matched budget + Mondrian lang x source
SHIFT_PAIR = [("full_lang", "gate_lang"), ("lang_thr:max_entropy", "max_entropy")]


def _o(g, r):
    o = outcome(g, r)
    return dict(miss=o["fnr"], budget=o["budget"], acc_in=o["acc_in"], acc_loss_vs_always=o["acc_loss_vs_always"],
                hurts_retrieved=o["hurts_retrieved"], n_missed=int((~r[g.helps.to_numpy(bool)]).sum()))


def shift_matched(df: pd.DataFrame, alphas=ALPHAS, risk: str = "fnr") -> pd.DataFrame:
    from analysis.review2 import ROWSETS, _rows
    d = labelled(df)
    rows = []
    for rs, (cp, tp) in ROWSETS.items():
        for src, dst in (("native", "parallel"), ("parallel", "native")):
            cal, test = _rows(d[d.subset == src], cp), _rows(d[d.subset == dst], tp)
            for a in alphas:
                for l in _langs(test):
                    g = test[test.lang == l]
                    cl = cal[cal.lang == l]
                    R = {}
                    for name, sc in SHIFT_PAIR:
                        c = cl[cl[f"score__{sc}"].notna()]
                        tau = crc_threshold(c[f"score__{sc}"], c["helps"], a, risk)
                        s = g[f"score__{sc}"].to_numpy(float)
                        R[name] = (np.where(np.isnan(s), np.inf, s) > tau, s)
                    base = dict(part="shift_matched_budget", rows=rs, direction=f"{src}->{dst}", lang=l, alpha=a,
                                n_test=len(g), n_test_pos=int(g.helps.sum()))
                    for (na, _), (nb, _) in ((SHIFT_PAIR[0], SHIFT_PAIR[1]), (SHIFT_PAIR[1], SHIFT_PAIR[0])):
                        ra, _ = R[na]
                        _, sb = R[nb]
                        rb_m = _matched_topk(sb, int(ra.sum()))
                        rows.append(dict(base, setting=na, rule="own CRC threshold", within_alpha=bool(
                            g.helps.any() and _o(g, ra)["miss"] <= a + EPS), **_o(g, ra)))
                        rows.append(dict(base, setting=f"{nb}@budget_of:{na}", rule="top-k at the other gate's budget",
                                         **_o(g, rb_m)))
    return pd.DataFrame(rows)


def mondrian_source(df: pd.DataFrame, alphas=ALPHAS, reps: int = G.REPS, seed: int = SEED, risk: str = "fnr") -> pd.DataFrame:
    """Random re-splits of each language's cal+test rows (original sizes, as guarantee.py). Threshold calibrated on
    the calibration part per language (Mondrian on language) or per language x source; evaluated on the test part's
    parallel and native rows separately. Plus the original split."""
    d = labelled(df)
    d = d[d.split.isin(["cal", "test"])]
    rng = np.random.default_rng(seed)
    acc = {}
    langs = _langs(d)
    G_ = {l: d[d.lang == l].reset_index(drop=True) for l in langs}
    n_cal = {l: int((G_[l].split == "cal").sum()) for l in langs}

    def one(cal_mask, tag):
        for l in langs:
            g = G_[l]
            for _, sc in SHIFT_PAIR:
                s = g[f"score__{sc}"].to_numpy(float)
                h = g.helps.to_numpy(bool)
                src = g.subset.to_numpy()
                for a in alphas:
                    cm = cal_mask[l] & ~np.isnan(s)
                    taus = {"lang": crc_threshold(s[cm], h[cm], a, risk)}
                    for so in ("native", "parallel"):
                        m = cm & (src == so)
                        taus[f"lang_x_source:{so}"] = crc_threshold(s[m], h[m], a, risk)
                    for so in ("parallel", "native"):
                        te = ~cal_mask[l] & (src == so)
                        gg = g[te]
                        ss = np.where(np.isnan(s[te]), np.inf, s[te])
                        for part, tau in (("lang", taus["lang"]), ("lang_x_source", taus[f"lang_x_source:{so}"])):
                            r = ss > tau
                            hh = h[te]
                            hurts = (gg.label == "hurts").to_numpy()
                            v = (float((~r[hh]).mean()) if hh.any() else np.nan, float(r.mean()),
                                 float(np.where(r, gg.rag_in_acc, gg.cb_in_acc).mean()), float((r & hurts).mean()),
                                 float(gg.rag_in_acc.mean()), int(hh.sum()), int((cm & (src == so)).sum()))
                            acc.setdefault((tag, l, sc, a, so, part), []).append(v)

    one({l: (G_[l].split == "cal").to_numpy() for l in langs}, "original split")
    for _ in range(reps):
        cm = {}
        for l in langs:
            m = np.zeros(len(G_[l]), bool)
            m[rng.permutation(len(m))[:n_cal[l]]] = True
            cm[l] = m
        one(cm, "resplits")
    rows = []
    for (tag, l, sc, a, so, part), v in acc.items():
        v = np.array(v, float)
        f = v[:, 0][~np.isnan(v[:, 0])]
        rows.append(dict(part="mondrian_lang_x_source", rows=tag, lang=l, score=sc, alpha=a, test_source=so,
                         calibration=part, n_resplits=len(v), mean_test_pos=float(v[:, 5].mean()),
                         mean_cal_rows=float(v[:, 6].mean()) if part == "lang_x_source" else np.nan,
                         miss=float(f.mean()) if len(f) else np.nan, miss_sd=float(f.std()) if len(f) else np.nan,
                         frac_miss_le_alpha=float((f <= a + EPS).mean()) if len(f) else np.nan,
                         within_alpha=bool(len(f) and f.mean() <= a + EPS), budget=float(v[:, 1].mean()),
                         acc_in=float(v[:, 2].mean()), hurts_retrieved=float(v[:, 3].mean()),
                         acc_loss_vs_always=float((v[:, 4] - v[:, 2]).mean())))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 6. answer length
def gold_len(answers) -> int:
    from src.evaluate import normalize_answer
    toks = [len(normalize_answer(str(a)).split()) for a in (answers or []) if str(a).strip()]
    toks = [t for t in toks if t > 0]
    return min(toks) if toks else 0


def _lbin(n):
    return "1" if n <= 1 else "2" if n == 2 else ">=3"


def answer_length(df: pd.DataFrame, n_boot: int = 1000, seed: int = SEED, alpha: float = 0.2, risk: str = "fnr",
                  n_boot_diff: int = N_BOOT_10K) -> pd.DataFrame:
    d = labelled(df)
    d = d.assign(gold_tokens=[gold_len(a) for a in d.answers])
    d = d.assign(len_bin=d.gold_tokens.map(_lbin))
    rows = []
    for sub in ("all", "native", "parallel"):
        ds = d if sub == "all" else d[d.subset == sub]
        for l in _langs(ds):
            for b in ("1", "2", ">=3", "all"):
                g = ds[(ds.lang == l) & ((ds.len_bin == b) if b != "all" else True)]
                if g.empty:
                    continue
                r = dict(part="by_length", subset=sub, lang=l, gold_len=b, n=len(g), share=len(g) / max(1, (ds.lang == l).sum()),
                         cb_acc=float(g.cb_in_acc.mean()), rag_acc=float(g.rag_in_acc.mean()),
                         helps=float((g.label == "helps").mean()), hurts=float((g.label == "hurts").mean()),
                         n_helps=int((g.label == "helps").sum()))
                for sig in ("max_entropy", "perplexity", "probe_en"):
                    if f"score__{sig}" not in g:
                        continue
                    for tgt in ("helps", "cb_wrong"):
                        gg = g[g[f"score__{sig}"].notna()]
                        pt, lo, hi = boot_ci_auc(gg[tgt], gg[f"score__{sig}"], n_boot, seed)
                        r.update({f"auc_{tgt}_{sig}": pt, f"auc_{tgt}_{sig}_lo": lo, f"auc_{tgt}_{sig}_hi": hi})
                rows.append(r)
    # sensitivity: drop >=3-token gold items (gates/probe unchanged: trained on train incl. long items)
    for excl, keep in (("none (main)", d), ("exclude >=3-token gold", d[d.len_bin != ">=3"])):
        B = {}
        for k, l in enumerate(_langs(keep)):
            g = keep[(keep.lang == l) & keep.score__max_entropy.notna()]
            y, s = g.helps.to_numpy(float), g.score__max_entropy.to_numpy(float)
            idx = np.random.default_rng(seed + k).integers(0, len(g), (n_boot_diff, len(g)))
            from analysis.review2 import boot_auc
            B[l] = (fast_auc(y, s), boot_auc(y, s, idx), len(g), int(y.sum()))
            yc = g.cb_wrong.to_numpy(float)
            B[l] += (fast_auc(yc, s),)
        cal, test = keep[keep.split == "cal"], keep[keep.split == "test"]
        for l, (a0, bs, n, npos, aerr) in B.items():
            r = dict(part="sensitivity", subset="all", lang=l, gold_len=excl, n=n, n_helps=npos,
                     auc_helps_max_entropy=a0, auc_helps_max_entropy_lo=_q(bs, .025), auc_helps_max_entropy_hi=_q(bs, .975),
                     auc_cb_wrong_max_entropy=aerr)
            if l != "en" and "en" in B:
                dd = bs - B["en"][1]
                r.update(diff_vs_en=a0 - B["en"][0], diff_lo=_q(dd, .025), diff_hi=_q(dd, .975), p_diff=_p(dd))
            for st, sc in (("full_lang", "gate_lang"), ("lang_thr:max_entropy", "max_entropy")):
                c = cal[(cal.lang == l) & cal[f"score__{sc}"].notna()]
                tau = crc_threshold(c[f"score__{sc}"], c.helps, alpha, risk)
                g = test[test.lang == l]
                rr = g[f"score__{sc}"].fillna(np.inf).to_numpy(float) > tau
                o = outcome(g, rr)
                r.update({f"{st}_miss": o["fnr"], f"{st}_budget": o["budget"], f"{st}_acc": o["acc_in"],
                          f"{st}_n_test": len(g), f"{st}_n_test_pos": int(g.helps.sum())})
            rows.append(r)
    return pd.DataFrame(rows)


LEN_CUTS = {"none": None, "exclude >=3-token gold": 3, "exclude >=2-token gold": 2}
LEN_SIGNALS = ("max_entropy", "perplexity", "probe_en")


def answer_length_within(df: pd.DataFrame, n_boot: int = N_BOOT_10K, seed: int = SEED, alpha: float = 0.2,
                         risk: str = "fnr", subsets=("all", "native"), signals=LEN_SIGNALS) -> pd.DataFrame:
    """Long-gold sensitivity of the within-error RQ1 test (REFEREE_REPORT.md round 2, Minor 6). For each cut
    (no cut; drop items whose shortest gold has >=3 tokens; drop >=2), each subset (all, native), signal and Indic
    language: AUC(Indic) - AUC(English) for target 'within_err' (helps vs useless, closed-book-wrong rows only) and
    'helps' (all rows). Bootstrap exactly as review2.rq1_diff_all (rng = default_rng(seed) per cell, Indic indices
    drawn first, English second, rows resampled independently per language; the within-error AUC is taken on the
    helps/useless rows of each resample), so with cut 'none' and target 'helps' p_boot equals rq1_diff_all.csv.
    part='gate': full_lang (gate_lang score, unchanged) with the per-language CRC threshold refit at alpha on the cut
    calibration rows; miss/budget/accuracy on the cut test rows (all, and native only)."""
    d = labelled(df)
    d = d.assign(gold_tokens=[gold_len(a) for a in d.answers])
    rows = []
    for cut, k in LEN_CUTS.items():
        keep = d if k is None else d[d.gold_tokens < k]
        for sub in subsets:
            ds = keep if sub == "all" else keep[keep.subset == sub]
            for sig in [s for s in signals if f"score__{s}" in ds]:
                en = ds[(ds.lang == "en") & ds[f"score__{sig}"].notna()]
                for l in [x for x in _langs(ds) if x != "en"]:
                    g = ds[(ds.lang == l) & ds[f"score__{sig}"].notna()]
                    if len(g) < 2 or len(en) < 2:
                        continue
                    rng = np.random.default_rng(seed)
                    il = rng.integers(0, len(g), (n_boot, len(g)))
                    ie = rng.integers(0, len(en), (n_boot, len(en)))
                    for tgt in ("within_err", "helps"):
                        A, Bs, N = {}, {}, {}
                        for who, x, ii in (("lang", g, il), ("en", en, ie)):
                            s = x[f"score__{sig}"].to_numpy(float)
                            pos = x.helps.to_numpy(bool)
                            neg = (x.label == "useless").to_numpy() if tgt == "within_err" else ~pos
                            A[who], Bs[who], N[who] = _pt_auc(pos, neg, s), _boot_auc_masked(pos, neg, s, ii), \
                                (int(pos.sum()), int(neg.sum()))
                        bs = Bs["lang"] - Bs["en"]
                        rows.append(dict(part="auc_diff", cut=cut, subset=sub, signal=sig, target=tgt, lang=l,
                                         bootstrap="independent per language", n_boot=n_boot,
                                         n_lang=len(g), n_pos_lang=N["lang"][0], n_neg_lang=N["lang"][1],
                                         n_en=len(en), n_pos_en=N["en"][0], n_neg_en=N["en"][1],
                                         auc_lang=A["lang"], auc_en=A["en"], diff=A["lang"] - A["en"],
                                         lo=_q(bs, .025), hi=_q(bs, .975), p_boot=_p(bs)))
        cal, test = keep[keep.split == "cal"], keep[keep.split == "test"]
        for l in _langs(keep):
            c = cal[(cal.lang == l) & cal.score__gate_lang.notna()]
            if c.empty:
                continue
            tau = crc_threshold(c.score__gate_lang, c.helps, alpha, risk)
            for sub in subsets:
                g = test[test.lang == l] if sub == "all" else test[(test.lang == l) & (test.subset == sub)]
                if g.empty:
                    continue
                o = outcome(g, g.score__gate_lang.fillna(np.inf).to_numpy(float) > tau)
                rows.append(dict(part="gate", cut=cut, subset=sub, signal="full_lang", lang=l, alpha=alpha,
                                 n_cal=len(c), n_cal_pos=int(c.helps.sum()), n_test=len(g),
                                 n_test_pos=int(g.helps.sum()), full_lang_miss=o["fnr"],
                                 full_lang_budget=o["budget"], full_lang_acc=o["acc_in"]))
    return pd.DataFrame(rows)


def answer_length_within_holm(t: pd.DataFrame) -> pd.DataFrame:
    """Holm within model group x cut x target x subset (rq1_diff_all convention: one family per target x subset;
    here 3 signals x 3 languages x 2 models = 18 tests for 7B+8B). Gate rows get no p-value."""
    if t.empty:
        return t
    a = add_holm(t[t.part == "auc_diff"], ["cut", "target", "subset"], ["p_boot"])
    return pd.concat([a, t[t.part != "auc_diff"]], ignore_index=True)


# ------------------------------------------------------------------ 7. probe targets
def probe_targets(df: pd.DataFrame, n_boot: int = 1000, seed: int = SEED) -> pd.DataFrame:
    d = labelled(df)
    rows = []
    for col, trained in (("probe_en", "helps"), ("probe_en_cbw", "cb_wrong")):
        if col not in d:
            continue
        for l in _langs(d):
            g = d[(d.lang == l) & d[col].notna()]
            for tgt in ("helps", "cb_wrong"):
                pt, lo, hi = boot_ci_auc(g[tgt], g[col], n_boot, seed)
                rows.append(dict(probe=col, trained_on=trained, lang=l, target=tgt, n=len(g),
                                 n_pos=int(g[tgt].sum()), auc=pt, lo=lo, hi=hi))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 8. retriever robustness (dense rerank, cross-lingual)
# pass -> question subset it must cover (cal+test rows). rag_xret: English MIRACL index, query = human question_en
# (parallel rows); rag_xret_native: English index, query = MT question_en (native rows).
ALT_PASSES = {"rag_dense": "all", "rag_xret": "parallel", "rag_xret_native": "native"}
# For English, retrieval from the English index with the English question IS the BM25 pass, so a missing English
# file for these passes falls back to rag.jsonl (the Indic-English comparison then uses the same English rows).
EN_FALLBACK = {"rag_xret": "rag", "rag_xret_native": "rag"}


def retriever_robustness(df: pd.DataFrame, results: Path, model: str, alpha: float = 0.2, risk: str = "fnr",
                         n_boot: int = N_BOOT_10K, seed: int = SEED, passes=tuple(ALT_PASSES)) -> pd.DataFrame:
    """For each alternative RAG pass that covers every gold-ok cal+test row it should cover (all rows for rag_dense,
    parallel rows for rag_xret), relabel gain with the alternative RAG answer and compare with BM25 rag on the same
    rows: helps rate, max-entropy gain AUC (+ Indic-English difference, independent bootstrap), and full_lang
    (gate fixed, threshold refit on the cal rows with the new labels) miss / budget / accuracy at alpha on test.
    Incomplete passes are reported as a 'skipped' row and not analysed."""
    from analysis.load import read_jsonl
    from src.evaluate import gain_label, score_row
    d = labelled(df)
    d = d[d.split.isin(["cal", "test"])]
    rows = []
    for pas, sub in [(p, ALT_PASSES[p]) for p in passes]:
        need = d if sub == "all" else d[d.subset == sub]
        alt, status = {}, {}
        for l in _langs(need):
            f = Path(results) / model / l / f"{pas}.jsonl"
            if not f.exists() and l == "en" and pas in EN_FALLBACK:
                f = Path(results) / model / l / f"{EN_FALLBACK[pas]}.jsonl"
            got = {r["id"]: r for r in read_jsonl(f)} if f.exists() else {}
            ids = set(need[need.lang == l].id)
            status[l] = (len(ids & set(got)), len(ids))
            alt.update({i: got[i] for i in ids & set(got)})
        if not status or any(a < b for a, b in status.values()):
            rows.append(dict(pass_=pas, lang="all", status="skipped: incomplete " + "; ".join(
                f"{l} {a}/{b}" for l, (a, b) in status.items())))
            continue
        g0 = need.copy()
        g0["alt_in_acc"] = [score_row({**alt[i], "answers": a}, ae)["in_acc"]
                            for i, a, ae in zip(g0.id, g0.answers, g0.answers_en)]
        g0["alt_label"] = [gain_label(c, r) for c, r in zip(g0.cb_in_acc, g0.alt_in_acc)]
        B = {}
        for k, l in enumerate(_langs(g0)):
            g = g0[g0.lang == l]
            s = g.score__max_entropy.to_numpy(float)
            idx = np.random.default_rng(seed + k).integers(0, len(g), (n_boot, len(g)))
            from analysis.review2 import boot_auc
            for ret, lab, accc in (("bm25", "label", "rag_in_acc"), (pas, "alt_label", "alt_in_acc")):
                y = (g[lab] == "helps").to_numpy(float)
                B[(l, ret)] = (fast_auc(y, s), boot_auc(y, s, idx))
                r = dict(pass_=pas, lang=l, retriever=ret, status="ok", rows=sub, n=len(g), helps=y.mean(),
                         hurts=float((g[lab] == "hurts").mean()), rag_acc=float(g[accc].mean()),
                         cb_acc=float(g.cb_in_acc.mean()), auc_helps_max_entropy=B[(l, ret)][0],
                         auc_lo=_q(B[(l, ret)][1], .025), auc_hi=_q(B[(l, ret)][1], .975))
                cal, te = g[g.split == "cal"], g[g.split == "test"]
                c = cal[cal.score__gate_lang.notna()]
                tau = crc_threshold(c.score__gate_lang, (c[lab] == "helps"), alpha, risk)
                rr = te.score__gate_lang.fillna(np.inf).to_numpy(float) > tau
                h = (te[lab] == "helps").to_numpy(bool)
                corr = np.where(rr, te[accc].to_numpy(float), te.cb_in_acc.to_numpy(float))
                r.update({"full_lang_miss": float((~rr[h]).mean()) if h.any() else np.nan, "full_lang_budget": float(rr.mean()),
                          "full_lang_acc": float(corr.mean()), "always_acc_test": float(te[accc].mean()),
                          "n_test": len(te), "n_test_pos": int(h.sum()), "alpha": alpha})
                rows.append(r)
        for r in rows:
            if r.get("pass_") == pas and r.get("lang") not in ("en", "all") and r.get("status") == "ok" and ("en", r["retriever"]) in B:
                a, b = B[(r["lang"], r["retriever"])], B[("en", r["retriever"])]
                dd = a[1] - b[1]
                r.update(diff_vs_en=a[0] - b[0], diff_lo=_q(dd, .025), diff_hi=_q(dd, .975), p_diff=_p(dd))
    return pd.DataFrame(rows).rename(columns={"pass_": "pass"})


# ------------------------------------------------------------------ driver
def compute(model: str, df: pd.DataFrame, info: dict, decisions: dict, alphas=ALPHAS, risk: str = "fnr",
            n_boot: int = 1000, n_boot_10k: int = N_BOOT_10K, reps: int = G.REPS, seed: int = SEED,
            results: Path | None = None, judge_csv: Path | None = None) -> dict:
    if "label" not in df or df["label"].isna().all():
        return {}
    T = {"rq1_decomposition": rq1_decomposition(df, n_boot_10k, seed),
         "equivalence": equivalence(df, decisions, n_boot, seed, 0.2),
         "guarantee_shift_matched": pd.concat([shift_matched(df, alphas, risk),
                                               mondrian_source(df, alphas, reps, seed, risk)], ignore_index=True),
         "answer_length": answer_length(df, n_boot, seed, 0.2, risk, n_boot_10k),
         "answer_length_within": answer_length_within(df, n_boot_10k, seed, 0.2, risk),
         "probe_targets": probe_targets(df, n_boot, seed)}
    draws = resplit_draws(df, alphas, reps, seed, risk)
    T["rq2_resplit_diff"] = rq2_resplit_diff(draws)
    if results is not None and any((Path(results) / model / l / f"{p}.jsonl").exists()
                                   for l in set(df.lang) for p in ALT_PASSES):
        T["retriever_robustness"] = retriever_robustness(df, results, model, 0.2, risk, n_boot_10k, seed)
    if judge_csv is not None:
        T["judge_label_flips"] = judge_label_flips(df, judge_csv, model)
    T = {k: _with_model(v, model) for k, v in T.items()}
    T["_draws"] = draws
    return T


CAPTIONS = dict(rq1_decomposition="Gain AUC decomposed: helps vs useless (within closed-book wrong) and helps vs correct",
                equivalence="TOST equivalence of LAG and maximum entropy (margins .01, .02)",
                rq2_resplit_diff="Setting differences over 1,000 calibration/test re-splits",
                policy_ranking="Compliant policies ranked by mean re-split accuracy (alpha=0.2)",
                guarantee_shift_matched="Native/parallel shift at matched budget; Mondrian by language x source",
                answer_length="Gain labels and RQ1 AUCs by gold-answer length",
                answer_length_within="Within-error gain AUC, Indic minus English, without long-gold items",
                probe_targets="English probe trained on helps vs on closed-book wrong",
                judge_label_flips="Gain labels recomputed with human judge labels on the judge sample",
                retriever_robustness="Gain labels with dense-reranked or cross-lingual retrieval vs BM25, same rows",
                holm_summary="Significant tests before and after Holm correction, per family")


def write_tables(parts: dict, tdir: Path):
    """parts: {model: compute(...) output}. Also adds Holm columns to existing test tables in tdir."""
    tdir = Path(tdir)
    names = [n for n in CAPTIONS if n not in ("policy_ranking", "holm_summary")]
    for n in names:
        ts = [p[n] for p in parts.values() if n in p and not p[n].empty]
        if not ts:
            continue
        t = pd.concat(ts, ignore_index=True)
        if n == "rq1_decomposition":
            t = decomposition_holm(t)
        if n == "answer_length_within":
            t = answer_length_within_holm(t)
        write(t, tdir, n, caption=CAPTIONS[n])
    lat = pd.read_csv(tdir / "latency.csv") if (tdir / "latency.csv").exists() else None
    pr = policy_ranking({m: p["_draws"] for m, p in parts.items() if "_draws" in p}, lat)
    if not pr.empty:
        write(pr, tdir, "policy_ranking", caption=CAPTIONS["policy_ranking"])
    hs = holm_tables(tdir)
    if not hs.empty:
        write(hs, tdir, "holm_summary", caption=CAPTIONS["holm_summary"])
    canonical_p_all(tdir)


def canonical_p_all(tdir: Path) -> pd.DataFrame:
    """One p-value per contrast (REFEREE_REPORT.md round 2, Minor 1). The all-rows gain-AUC difference Indic - English
    is tested in two places: rq1_diff_all.csv (p_boot; 10k resamples, rng seeded per cell, parallel subset paired by
    item) and rq1_decomposition.csv (p_all; 10k resamples, rng seeded per language, parallel subset unpaired). Same
    rows, same point estimate, same Holm family (model group x subset, 4 signals x 3 languages x 2 models), but
    different Monte Carlo draws, so the Holm values differed in the third decimal. rq1_diff_all.csv is the canonical
    source: p_all / p_all_holm in rq1_decomposition.csv are overwritten with its p_boot / p_boot_holm (target=helps);
    the decomposition's own draws are kept as p_all_decomp_draws for transparency. p_within and p_std exist only in
    rq1_decomposition.csv and are unchanged."""
    fd, fa = Path(tdir) / "rq1_decomposition.csv", Path(tdir) / "rq1_diff_all.csv"
    if not (fd.exists() and fa.exists()):
        return pd.DataFrame()
    d, a = pd.read_csv(fd), pd.read_csv(fa)
    if "p_all" not in d or "p_boot_holm" not in a:
        return d
    if "p_all_decomp_draws" not in d:
        d["p_all_decomp_draws"] = d["p_all"]
    k = ["model", "subset", "signal", "lang"]
    a = a[a.target == "helps"].drop_duplicates(k).set_index(k)
    key = pd.MultiIndex.from_frame(d[k])
    hit = key.isin(a.index)
    d["p_all"] = np.where(hit, a.reindex(key)["p_boot"].to_numpy(), np.nan)
    d["p_all_holm"] = np.where(hit, a.reindex(key)["p_boot_holm"].to_numpy(), np.nan)
    d["p_all_source"] = np.where(hit, "rq1_diff_all.csv (p_boot, p_boot_holm)", "")
    write(d, tdir, "rq1_decomposition", caption=CAPTIONS["rq1_decomposition"])
    return d


def judge_label_flips(df: pd.DataFrame, judge_csv: Path, model: str) -> pd.DataFrame:
    """Gain-label sensitivity to the human judge sample: for every labelled judge row (one pass of one question),
    replace that pass's automatic In-Accuracy by the human label, keep the other pass automatic, and recount
    the 4-class label and helps/not-helps. Rows of other models or not in the frame are ignored."""
    from src.evaluate import gain_label
    j = pd.read_csv(judge_csv) if Path(judge_csv).exists() else pd.DataFrame()
    if j.empty or "human_correct" not in j:
        return pd.DataFrame()
    j = j[(j.model == model) & j.human_correct.notna()]
    d = labelled(df).set_index("id")
    rows = []
    for l in [x for x in LANG_ORDER if x in set(j.lang)] + ["all"]:
        g = j if l == "all" else j[j.lang == l]
        g = g[g.id.isin(d.index)]
        if g.empty:
            continue
        cb = d.loc[g.id, "cb_in_acc"].to_numpy(float)
        rag = d.loc[g.id, "rag_in_acc"].to_numpy(float)
        auto = d.loc[g.id, "label"].to_numpy()
        h = g.human_correct.to_numpy(float)
        is_cb = (g["pass"] == "closed_book").to_numpy()
        new = np.array([gain_label(hc if c_ else c, r if c_ else hc) for hc, c_, c, r in zip(h, is_cb, cb, rag)])
        auto_pass = np.where(is_cb, cb, rag)
        rows.append(dict(model=model, lang=l, n_labelled=len(g), n_closed_book=int(is_cb.sum()),
                         n_rag=int((~is_cb).sum()), n_correctness_disagree=int((auto_pass != h).sum()),
                         n_auto_helps=int((auto == "helps").sum()), n_human_helps=int((new == "helps").sum()),
                         n_label_flips_4class=int((new != auto).sum()),
                         n_helps_flips=int(((new == "helps") != (auto == "helps")).sum()),
                         helps_to_not=int(((auto == "helps") & (new != "helps")).sum()),
                         not_to_helps=int(((auto != "helps") & (new == "helps")).sum()),
                         note="unweighted judge sample (robust_only stratum oversampled); not a population rate"))
    return pd.DataFrame(rows)


def xret_gold_all(results: Path, data: Path, model: str, cache: Path, seed: int = SEED, risk: str = "fnr",
                  n_boot: int = N_BOOT_10K, hits_dir: Path | None = None, embed_model=None) -> pd.DataFrame:
    """rag_xret on all 200 parallel cal+test rows (gold_filter=all frame; gates refit on that frame's train rows, as
    the *__gold_all robustness tables)."""
    from analysis.frames import scored_frame
    if not any((Path(results) / model / l / "rag_xret.jsonl").exists() for l in LANG_ORDER):
        return pd.DataFrame()
    df, info = scored_frame(Path(results), Path(data), model, Path(cache), seed, "in_acc", "all", hits_dir, embed_model)
    if not info:
        return pd.DataFrame()
    return _with_model(retriever_robustness(df, results, model, 0.2, risk, n_boot, seed, passes=("rag_xret",))
                       .assign(gold_filter="all"), model)


def main(argv=None):
    from analysis import experiments as X
    from analysis.frames import add_common_args, scored_frame
    from analysis.load import discover
    from src import evaluate
    ap = add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--n-boot-10k", type=int, default=N_BOOT_10K)
    ap.add_argument("--resplits", type=int, default=G.REPS)
    ap.add_argument("--risk", default="fnr")
    ap.add_argument("--only-answer-length-within", action="store_true",
                    help="only answer_length_within.csv (other tables untouched)")
    ap.add_argument("--only-retriever-judge", action="store_true",
                    help="only retriever_robustness(.__gold_all) and judge_label_flips (other tables untouched)")
    args = ap.parse_args(argv)
    np.seterr(all="ignore")
    evaluate.configure(script_robust=not args.strict_match, accept_en_aliases=not args.no_en_aliases)
    parts = {}
    for m in args.models or list(discover(Path(args.results))):
        print(f"[{m}] loading + scoring (with ablations, as make_all)")
        df, info = scored_frame(Path(args.results), Path(args.data), m, Path(args.out) / "cache", args.seed,
                                args.label_metric, args.gold_filter, Path(args.hits_dir), args.embed_model, ablations=True)
        if not info:
            continue
        if args.only_answer_length_within:
            parts[m] = {"answer_length_within": _with_model(answer_length_within(
                df, args.n_boot_10k, args.seed, 0.2, args.risk), m)}
            continue
        if args.only_retriever_judge:
            parts[m] = {"retriever_robustness": _with_model(retriever_robustness(
                df, Path(args.results), m, 0.2, args.risk, args.n_boot_10k, args.seed), m),
                "judge_label_flips": judge_label_flips(df, Path(args.out) / "judge_check.csv", m)}
            continue
        _, dec = X.settings_table(df, info, ALPHAS, args.risk)
        print(f"[{m}] referee analyses")
        parts[m] = compute(m, df, info, dec, ALPHAS, args.risk, args.n_boot, args.n_boot_10k, args.resplits, args.seed,
                           Path(args.results), Path(args.out) / "judge_check.csv")
    if args.only_answer_length_within:
        ts = [p["answer_length_within"] for p in parts.values() if not p["answer_length_within"].empty]
        if ts:
            write(answer_length_within_holm(pd.concat(ts, ignore_index=True)), Path(args.out) / "tables",
                  "answer_length_within", caption=CAPTIONS["answer_length_within"])
        return
    if args.only_retriever_judge:
        for n in ("retriever_robustness", "judge_label_flips"):
            ts = [p[n] for p in parts.values() if not p[n].empty]
            if ts:
                write(pd.concat(ts, ignore_index=True), Path(args.out) / "tables", n, caption=CAPTIONS[n])
    else:
        write_tables(parts, Path(args.out) / "tables")
    xa = [xret_gold_all(Path(args.results), Path(args.data), m, Path(args.out) / "cache", args.seed, args.risk,
                        args.n_boot_10k, Path(args.hits_dir), args.embed_model) for m in parts]
    xa = [x for x in xa if not x.empty]
    if xa:
        write(pd.concat(xa, ignore_index=True), Path(args.out) / "tables", "retriever_robustness__gold_all",
              caption="Cross-lingual retrieval vs BM25 on all parallel cal+test rows (gold_filter=all)")


if __name__ == "__main__":
    main()
