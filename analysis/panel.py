"""PANEL_REVIEW.md merged action list, CPU-only items 11-18 (+22). Saved outputs only; no LLM is loaded.

    python -m analysis.panel --results results --out analysis [--models ...] [--items 11 12 ...]

Writes into {out}/tables (CSV + .tex):
  crossfit_auc.csv, crossfit_auc_diff.csv, crossfit_settings.csv, crossfit_paired.csv, crossfit_budget_auc.csv  (11)
      K=5 cross-fitting. Folds are assigned per question key (a parallel item has the same key in every language,
      so it is held out in every language at once), stratified by subset, seed 13. For fold k: test = fold k,
      calibration = fold k+1 (mod K), train = the other three folds (60/20/20, as the fixed split). Probe, gates
      and thresholds are refit per fold with the unchanged pipeline (scoring.score_all, experiments.settings_table);
      every labelled question is held out exactly once. CIs: 1,000 bootstrap resamples of questions (thresholds
      fixed at their fold values, i.e. conditional on the calibration draws). Indic - English contrasts resample
      question keys (cluster bootstrap; parallel items move together in both languages). fixed_* columns repeat the
      same statistic on the original split (spot-check against rq1_auc.csv / settings.csv / budget_auc.csv).
  guarantee_ci.csv      (12) nested bootstrap for the re-split check; Clopper-Pearson per shift cell; pooled Indic
                        shift miss with a cluster bootstrap.
  label_noise_bound.csv (13) within-error AUC under matcher noise estimated from the human judge labels.
  ltt_lang.csv          (14) per-language Learn-then-Test (binomial p-values, fixed-sequence, delta=.1) vs CRC.
  cost_tokens.csv, break_even.csv (15) logged prompt/generated tokens per policy, measured BM25 search time added
                        to latency, accuracy - lambda * cost.
  data_checks.csv       (16) kept vs dropped parallel items, recall after the 1,000-character truncation, answer
                        token counts, share of correct answers that need script-robust matching.
  policy_ranking_dense.csv (17) re-split policy ranking with BGE-M3-reranked RAG labels on the cal+test rows.
  rq1_pooled.csv        (18) median composition share over all 24 cells (bootstrap CI) and the model-pooled
                        Indic - English contrast per language.
  weighted_conformal.csv (22) native -> parallel shift with Tibshirani et al. (2019) weighted CRC.
All analyses here are post hoc (exploratory) in the sense of setup.tex.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from scipy.stats import binom, rankdata

from analysis import experiments as X
from analysis import guarantee as G
from analysis.experiments import ALPHAS, labelled
from analysis.load import LANG_ORDER, read_jsonl
from analysis.scoring import score_all
from analysis.tables import write
from src.conformal import crc_threshold

SEED = 13
K = 5
B = 1000
EPS = 1e-9
MAIN = ("qwen2.5-7b", "llama3.1-8b")
INDIC = ("hi", "te", "bn")
TIMING = "results/bm25_search_timing.csv"
CF_SCORES = ["max_entropy", "mean_entropy", "perplexity", "probe_en", "xling_disagree", "gate_en", "gate_lang",
             "gate_pooled"]
TRAINED = ("gate_", "probe_")  # probe_en is trained on English train rows
CF_SETTINGS = ["always", "never", "oracle", "full_lang", "en_gate+lang_thr", "en_only", "pooled+mondrian",
               "pooled+global", "lang_thr:max_entropy", "en_thr:max_entropy"]
CF_PAIRS = [("full_lang", "always"), ("full_lang", "en_only"), ("en_gate+lang_thr", "en_only"),
            ("full_lang", "lang_thr:max_entropy"), ("full_lang", "pooled+global"), ("en_gate+lang_thr", "always"),
            ("lang_thr:max_entropy", "always")]
BAUC_METHODS = ["gate_lang", "gate_en", "max_entropy", "perplexity", "oracle"]
SCORE_COLS = ("probe_en", "probe_en_cbw", "probe_inlang")


def _langs(d):
    return [l for l in LANG_ORDER if l in set(d["lang"])]


def _q(v, a):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return float(np.quantile(v, a)) if len(v) else np.nan


def _p(bs):
    bs = np.asarray(bs, float)
    bs = bs[~np.isnan(bs)]
    return float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))) if len(bs) else np.nan


def qkey(d: pd.DataFrame) -> pd.Series:
    """Question key: parallel items share it across languages (en-par-0001 ~ hi-par-0001); native ids stay unique."""
    return pd.Series(np.where(d["subset"].eq("parallel"), d["id"].str.split("-", n=1).str[1], d["id"]), index=d.index)


def boot_auc(pos, neg, s, idx, valid=None):
    """AUC(pos vs neg) on every bootstrap row of idx (B x n); valid masks out padded entries."""
    P, N = pos[idx], neg[idx]
    if valid is not None:
        P, N = P & valid, N & valid
    S = np.where(P | N, s[idx], np.nan)
    R = rankdata(S, axis=1, nan_policy="omit")
    n1, n0 = P.sum(1).astype(float), N.sum(1).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((n1 > 0) & (n0 > 0), (np.nansum(np.where(P, R, 0), 1) - n1 * (n1 + 1) / 2) / (n1 * n0), np.nan)


def auc_pt(pos, neg, s):
    return float(boot_auc(pos, neg, s, np.arange(len(s))[None, :])[0])


def _targets(g):
    h = g["helps"].to_numpy(bool)
    return {"helps": (h, ~h), "cb_wrong": (g["cb_wrong"].to_numpy(bool), ~g["cb_wrong"].to_numpy(bool)),
            "within_err": (h, (g["label"] == "useless").to_numpy())}


def _key_rows(keys_by_lang: dict, rng, n_boot: int):
    """Cluster bootstrap over the union of question keys: {lang: (idx B x |U|, valid B x |U|)}."""
    U = sorted(set().union(*[set(k) for k in keys_by_lang.values()]))
    pos = {u: i for i, u in enumerate(U)}
    S = rng.integers(0, len(U), (n_boot, len(U)))
    out = {}
    for l, ks in keys_by_lang.items():
        row_of = np.full(len(U), -1)
        row_of[[pos[k] for k in ks]] = np.arange(len(ks))
        r = row_of[S]
        out[l] = (np.where(r >= 0, r, 0), r >= 0)
    return out


# ================================================================== 11. cross-fitting
def assign_folds(d: pd.DataFrame, k: int = K, seed: int = SEED) -> pd.Series:
    keys = qkey(d)
    rng = np.random.default_rng(seed)
    fold = {}
    for sub in sorted(set(d["subset"])):
        ks = sorted(set(keys[d["subset"] == sub]))
        for pos, i in enumerate(rng.permutation(len(ks))):
            fold[ks[i]] = pos % k
    return keys.map(fold).astype(int)


def crossfit(df: pd.DataFrame, hidden: dict, alphas=ALPHAS, risk: str = "fnr", k: int = K, seed: int = SEED) -> dict:
    """Refit probe + gates + thresholds per fold. Returns held-out scores, per-fold settings rows and decisions."""
    base = df.drop(columns=[c for c in df if c.startswith(("score__", "tp_")) or c in SCORE_COLS])
    fold = assign_folds(base, k, seed).to_numpy()
    held, st_rows, dec = [], [], {}
    for f in range(k):
        dk = base.copy()
        dk["split"] = np.where(fold == f, "test", np.where(fold == (f + 1) % k, "cal", "train"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dk, info = score_all(dk, hidden, seed, ablations=False)
            st, de = X.settings_table(dk, info, alphas, risk)
        st_rows.append(st.assign(fold=f))
        for key, v in de.items():
            dec.setdefault(key, []).append(v)
        t = labelled(dk[dk.split == "test"])
        keep = ["lang", "id", "subset", "helps", "cb_wrong", "label", "cb_in_acc", "rag_in_acc"]
        held.append(t[keep + [c for c in t if c.startswith("score__")]].assign(fold=f))
    dec = {kk: tuple(np.concatenate([x[i] for x in v]) for i in range(3)) for kk, v in dec.items()}
    return dict(held=pd.concat(held, ignore_index=True), settings=pd.concat(st_rows, ignore_index=True),
                decisions=dec, info=info)


def _fixed_eval_rows(df, m):
    d = labelled(df)
    return d[d.split != "train"] if m.startswith(TRAINED) else d


def crossfit_auc(df: pd.DataFrame, cf: dict, n_boot: int = B, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    H = cf["held"]
    rows, diffs = [], []
    rng = np.random.default_rng(seed)
    langs = _langs(H)
    for m in [x for x in CF_SCORES if f"score__{x}" in H]:
        col = f"score__{m}"
        per = {}
        for l in langs:
            g = H[(H.lang == l) & H[col].notna()]
            if g.empty:
                continue
            s = g[col].to_numpy(float)
            fx = _fixed_eval_rows(df, m)
            fx = fx[(fx.lang == l) & fx[col].notna()]
            idx = rng.integers(0, len(g), (n_boot, len(g)))
            per[l] = (g, s)
            for tgt, (pos, neg) in _targets(g).items():
                bs = boot_auc(pos, neg, s, idx)
                fa = [auc_pt(*_targets(gf)[tgt], gf[col].to_numpy(float)) for _, gf in g.groupby("fold")]
                fp, fn = _targets(fx)[tgt]
                rows.append(dict(lang=l, method=m, target=tgt, n=len(g), n_pos=int(pos.sum()), n_neg=int(neg.sum()),
                                 auc=auc_pt(pos, neg, s), lo=_q(bs, .025), hi=_q(bs, .975),
                                 auc_fold_mean=float(np.nanmean(fa)), auc_fold_sd=float(np.nanstd(fa)),
                                 fixed_n=len(fx), fixed_auc=auc_pt(fp, fn, fx[col].to_numpy(float)),
                                 fixed_rows="cal+test" if m.startswith(TRAINED) else "all"))
        if "en" not in per:
            continue
        for l in [x for x in per if x != "en"]:
            (ge, se), (gl, sl) = per["en"], per[l]
            kr = _key_rows({"en": qkey(ge).tolist(), l: qkey(gl).tolist()}, rng, n_boot)
            te, tl = _targets(ge), _targets(gl)
            for tgt in te:
                be = boot_auc(*te[tgt], se, *kr["en"])
                bl = boot_auc(*tl[tgt], sl, *kr[l])
                dd = bl - be
                diffs.append(dict(lang=l, method=m, target=tgt, auc_lang=auc_pt(*tl[tgt], sl),
                                  auc_en=auc_pt(*te[tgt], se), diff=auc_pt(*tl[tgt], sl) - auc_pt(*te[tgt], se),
                                  lo=_q(dd, .025), hi=_q(dd, .975), p_boot=_p(dd), n_lang=len(gl), n_en=len(ge),
                                  bootstrap="cluster over question keys"))
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def _dec_arrays(cf, alpha, lang, setting, helps_of):
    ids, corr, ret = cf["decisions"][(alpha, lang, setting)]
    return ids, corr.astype(float), ret.astype(bool), np.array([helps_of[i] for i in ids], bool)


def crossfit_settings(df: pd.DataFrame, cf: dict, alphas=ALPHAS, risk: str = "fnr", n_boot: int = B, seed: int = SEED):
    H = cf["held"]
    helps_of = dict(zip(H.id, H.helps.astype(bool)))
    fixed, _ = X.settings_table(df, cf.get("fixed_info", {}), alphas, risk)
    fixed = fixed.set_index(["alpha", "lang", "setting"])
    per_fold = cf["settings"]
    rows, prs = [], []
    rng = np.random.default_rng(seed)
    for a in alphas:
        for l in _langs(H):
            have = [s for s in CF_SETTINGS if (a, l, s) in cf["decisions"]]
            if not have:
                continue
            n = len(cf["decisions"][(a, l, have[0])][0])
            idx = rng.integers(0, n, (n_boot, n))
            BS = {}
            for s in have:
                ids, c, r, h = _dec_arrays(cf, a, l, s, helps_of)
                bacc, bbud = c[idx].mean(1), r[idx].mean(1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    bmiss = (h[idx] & ~r[idx]).sum(1) / h[idx].sum(1)
                BS[s] = (ids, c, r, h, bacc, bbud, bmiss)
                pf = per_fold[(per_fold.alpha == a) & (per_fold.lang == l) & (per_fold.setting == s)]
                fx = fixed.loc[(a, l, s)] if (a, l, s) in fixed.index else None
                rows.append(dict(alpha=a, lang=l, setting=s, n=n, n_helps=int(h.sum()),
                                 acc=c.mean(), acc_lo=_q(bacc, .025), acc_hi=_q(bacc, .975),
                                 budget=r.mean(), budget_lo=_q(bbud, .025), budget_hi=_q(bbud, .975),
                                 miss=float((~r[h]).mean()) if h.any() else np.nan, miss_lo=_q(bmiss, .025),
                                 miss_hi=_q(bmiss, .975), miss_fold_mean=float(pf.fnr.mean()),
                                 miss_fold_sd=float(pf.fnr.std(ddof=0)),
                                 folds_miss_le_alpha=int((pf.fnr <= a + EPS).sum()), n_folds=len(pf),
                                 miss_le_alpha=bool(h.any() and (~r[h]).mean() <= a + EPS),
                                 miss_ci_excludes_alpha_above=bool(_q(bmiss, .025) > a),
                                 fixed_acc=np.nan if fx is None else fx.acc_in,
                                 fixed_budget=np.nan if fx is None else fx.budget,
                                 fixed_miss=np.nan if fx is None else fx.fnr,
                                 fixed_n=np.nan if fx is None else fx.n_test))
            for sa, sb in CF_PAIRS:
                if sa not in BS or sb not in BS:
                    continue
                A_, B_ = BS[sa], BS[sb]
                assert (A_[0] == B_[0]).all()
                r = dict(alpha=a, lang=l, a=sa, b=sb, n=n)
                for j, q in ((4, "acc"), (5, "budget"), (6, "miss")):
                    pt = {4: A_[1].mean() - B_[1].mean(), 5: A_[2].mean() - B_[2].mean(),
                          6: (~A_[2][A_[3]]).mean() - (~B_[2][B_[3]]).mean() if A_[3].any() else np.nan}[j]
                    dd = A_[j] - B_[j]
                    r.update({f"{q}_diff": pt, f"{q}_lo": _q(dd, .025), f"{q}_hi": _q(dd, .975), f"{q}_p": _p(dd)})
                n10 = int(((A_[1] == 1) & (B_[1] == 0)).sum())
                n01 = int(((A_[1] == 0) & (B_[1] == 1)).sum())
                from scipy.stats import binomtest
                r.update(a_only=n10, b_only=n01,
                         mcnemar_p=float(binomtest(n10, n10 + n01, .5).pvalue) if n10 + n01 else 1.0)
                prs.append(r)
    return pd.DataFrame(rows), pd.DataFrame(prs)


def crossfit_budget_auc(df: pd.DataFrame, cf: dict, n_boot: int = B, seed: int = SEED) -> pd.DataFrame:
    """Budget-curve AUC per fold (each fold ranked by its own fitted gate), weighted mean over folds; bootstrap
    resamples questions within folds. LAG - max entropy difference uses the same resamples."""
    H = cf["held"]
    rng = np.random.default_rng(seed)
    rows = []
    fixed = labelled(df)
    fixed = fixed[fixed.split == "test"]
    for l in _langs(H):
        g = H[H.lang == l]
        folds = [gf for _, gf in g.groupby("fold")]
        w = np.array([len(gf) for gf in folds], float) / len(g)
        idx = [rng.integers(0, len(gf), (n_boot, len(gf))) for gf in folds]
        ms = [m for m in BAUC_METHODS if f"score__{m}" in g and g[f"score__{m}"].notna().all()]
        pt, bs = {}, {}
        for m in ms + ["random"]:
            vals, bv = [], np.zeros(n_boot)
            for wf, gf, ix in zip(w, folds, idx):
                cb, rag = gf.cb_in_acc.to_numpy(float), gf.rag_in_acc.to_numpy(float)
                f = (lambda c, r, s: (c.mean() + r.mean()) / 2) if m == "random" else X.curve_auc
                s = np.zeros(len(gf)) if m == "random" else gf[f"score__{m}"].to_numpy(float)
                vals.append(f(cb, rag, s))
                bv += wf * np.array([f(cb[i], rag[i], s[i]) for i in ix])
            pt[m], bs[m] = float(np.dot(w, vals)), bv
            fg = fixed[fixed.lang == l]
            fa = (fg.cb_in_acc.mean() + fg.rag_in_acc.mean()) / 2 if m == "random" else \
                X.curve_auc(fg.cb_in_acc.to_numpy(float), fg.rag_in_acc.to_numpy(float), fg[f"score__{m}"].to_numpy(float))
            rows.append(dict(lang=l, method=m, n=len(g), auc=pt[m], lo=_q(bv, .025), hi=_q(bv, .975), fixed_auc=fa,
                             fixed_n=len(fg)))
        for a_, b_ in (("gate_lang", "max_entropy"), ("gate_en", "max_entropy"), ("gate_lang", "gate_en"),
                       ("gate_lang", "random")):
            if a_ in pt and b_ in pt:
                dd = bs[a_] - bs[b_]
                fd = [r_ for r_ in rows if r_["lang"] == l]
                fa = {r_["method"]: r_["fixed_auc"] for r_ in fd}
                rows.append(dict(lang=l, method=f"{a_} - {b_}", n=len(g), auc=pt[a_] - pt[b_], lo=_q(dd, .025),
                                 hi=_q(dd, .975), p_boot=_p(dd), fixed_auc=fa[a_] - fa[b_],
                                 fixed_n=int((fixed.lang == l).sum())))
    return pd.DataFrame(rows)


# ================================================================== 12. nested uncertainty for the guarantee checks
def _sub_arrays(A: dict, idx: dict) -> dict:
    out = {}
    for l, v in A.items():
        i = idx[l]
        out[l] = dict(s={k: x[i] for k, x in v["s"].items()}, helps=v["helps"][i], cb=v["cb"][i], rag=v["rag"][i],
                      is_cal=v["is_cal"][i], n_cal=v["n_cal"])
    return out


def _mean_miss_over_resplits(A, alphas, settings, risk, reps, rng, idx=None):
    """Mean missed-gain rate over random cal/test partitions. With idx (a bootstrap sample of each language's pool),
    the partition is drawn over the ORIGINAL questions and every resampled copy follows its question, so a question
    never sits in both the calibration and the test part (calibration/test sizes then vary around the originals)."""
    Ab = A if idx is None else _sub_arrays(A, idx)
    acc = {}
    for _ in range(reps):
        cal_idx = {}
        for l in A:
            m = np.zeros(len(A[l]["helps"]), bool)
            m[rng.permutation(len(m))[:A[l]["n_cal"]]] = True
            cal_idx[l] = m if idx is None else m[idx[l]]
        for kk, v in G._evaluate(Ab, cal_idx, alphas, settings, risk).items():
            acc.setdefault(kk, []).append(v[0])
    return {kk: float(np.nanmean(v)) for kk, v in acc.items()}


def nested_resplit(df: pd.DataFrame, alphas=ALPHAS, risk="fnr", outer: int = 200, inner: int = 50, point_reps: int = 200,
                   seed: int = SEED) -> pd.DataFrame:
    """P2-1: bootstrap each language's 313-question cal+test pool (outer), repeat the random re-split inside (inner);
    CI of the mean missed-gain rate = percentiles over outer draws. Verdict 'meets' only if the upper bound <= alpha,
    'fails' only if the lower bound > alpha."""
    settings = [x for x in G.SETTINGS if f"score__{x[1]}" in df]
    A = G._arrays(df, sorted({s for _, s, _ in settings}))
    rng = np.random.default_rng(seed)
    point = _mean_miss_over_resplits(A, alphas, settings, risk, point_reps, rng)
    outs = {}
    for _ in range(outer):
        idx = {l: rng.integers(0, len(A[l]["helps"]), len(A[l]["helps"])) for l in A}
        for kk, v in _mean_miss_over_resplits(A, alphas, settings, risk, inner, rng, idx).items():
            outs.setdefault(kk, []).append(v)
    rows = []
    for (name, l, a), v in outs.items():
        lo, hi = _q(v, .025), _q(v, .975)
        rows.append(dict(part="resplit_nested", setting=name, lang=l, alpha=a, miss=point.get((name, l, a), np.nan),
                         lo=lo, hi=hi, verdict="meets" if hi <= a + EPS else "fails" if lo > a + EPS else "inconclusive",
                         n_pool=len(A[l]["helps"]), n_helps_pool=int(A[l]["helps"].sum()),
                         method=f"{outer} pool bootstraps x {inner} re-splits; point = mean over {point_reps} re-splits"))
    return pd.DataFrame(rows)


def clopper_pearson(k, n, level=.95):
    a = (1 - level) / 2
    lo = beta_dist.ppf(a, k, n - k + 1) if k > 0 else 0.0
    hi = beta_dist.ppf(1 - a, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def shift_cells(df: pd.DataFrame, alphas=ALPHAS, risk="fnr") -> pd.DataFrame:
    from analysis.review2 import guarantee_shift
    t = guarantee_shift(df, alphas, risk)
    if t.empty:
        return t
    ci = [clopper_pearson(k, n) if n else (np.nan, np.nan) for k, n in zip(t.n_missed, t.n_test_pos)]
    t = t.assign(part="shift_cell", lo=[c[0] for c in ci], hi=[c[1] for c in ci],
                 method="Clopper-Pearson 95% on n_missed / n_test_pos")
    t["verdict"] = np.where(t.hi <= t.alpha + EPS, "meets", np.where(t.lo > t.alpha + EPS, "fails", "inconclusive"))
    return t


def _shift_parts(d: pd.DataFrame, rowset: str, src: str, dst: str, scores) -> dict:
    """{lang: (cal arrays, test arrays)}; arrays = {score: values, 'h': helps}, rows sorted by id."""
    from analysis.review2 import ROWSETS, _rows
    cp, tp = ROWSETS[rowset]
    out = {}
    for l in _langs(d):
        dl = d[d.lang == l]
        c = _rows(dl[dl.subset == src], cp).sort_values("id")
        t = _rows(dl[dl.subset == dst], tp).sort_values("id")
        out[l] = tuple({**{s: x[f"score__{s}"].to_numpy(float) for s in scores}, "h": x.helps.to_numpy(bool)}
                       for x in (c, t))
    return out


def _tau_np(s, h, a, risk):
    ok = ~np.isnan(s)
    return crc_threshold(s[ok], h[ok], a, risk)


def shift_pooled(frames: dict, alphas=ALPHAS, risk="fnr", n_boot: int = B, seed: int = SEED) -> pd.DataFrame:
    """Pooled Indic missed-gain rate (sum missed / sum test positives over hi, te, bn) under native<->parallel shift,
    cluster bootstrap: questions resampled within language and part (calibration source rows, test target rows),
    thresholds recomputed per resample; the same question resample is used for every model in a group."""
    from analysis.review2 import ROWSETS, SHIFT_SETTINGS
    if not frames:
        return pd.DataFrame()
    rows = []
    groups = {m: [m] for m in frames}
    if set(MAIN) <= set(frames):
        groups["7B+8B"] = list(MAIN)
    sets = [x for x in SHIFT_SETTINGS if all(f"score__{x[1]}" in frames[m] for m in frames)]
    scores = sorted({x[1] for x in sets})
    for rs in ROWSETS:
        for src, dst in (("native", "parallel"), ("parallel", "native")):
            P = {m: _shift_parts(labelled(frames[m]), rs, src, dst, scores) for m in frames}
            m0 = next(iter(P))
            langs = list(P[m0])
            rng = np.random.default_rng(seed)
            draws = [None] + [{l: (rng.integers(0, len(P[m0][l][0]["h"]), len(P[m0][l][0]["h"])),
                                   rng.integers(0, len(P[m0][l][1]["h"]), len(P[m0][l][1]["h"]))) for l in langs}
                              for _ in range(n_boot)]
            res = {}
            for dr in draws:
                for m in frames:
                    parts = {l: tuple(x if dr is None else {k: v[dr[l][j]] for k, v in x.items()} for j, x in enumerate(ct))
                             for l, ct in P[m].items()}
                    for a in alphas:
                        for name, score, where in sets:
                            if where == "global":
                                tg = _tau_np(np.concatenate([parts[l][0][score] for l in langs]),
                                             np.concatenate([parts[l][0]["h"] for l in langs]), a, risk)
                            km = npos = 0
                            for l in [x for x in INDIC if x in parts]:
                                c, t = parts[l]
                                cl = parts["en"][0] if where == "en" else c
                                tau = tg if where == "global" else _tau_np(cl[score], cl["h"], a, risk)
                                r = np.where(np.isnan(t[score]), np.inf, t[score]) > tau
                                km += int((~r[t["h"]]).sum())
                                npos += int(t["h"].sum())
                            res.setdefault((m, a, name), []).append((km, npos))
            for a in alphas:
                for name, _, _ in sets:
                    for gname, ms in groups.items():
                        arr = np.sum([np.array(res[(m, a, name)], float) for m in ms], axis=0)
                        pt = arr[0, 0] / arr[0, 1]
                        bs = arr[1:, 0] / arr[1:, 1]
                        lo, hi = _q(bs, .025), _q(bs, .975)
                        rows.append(dict(part="shift_pooled_indic", model=gname, rows=rs, direction=f"{src}->{dst}",
                                         alpha=a, setting=name, lang="indic", n_test_pos=int(arr[0, 1]),
                                         n_missed=int(arr[0, 0]), miss=pt, lo=lo, hi=hi,
                                         verdict="meets" if hi <= a + EPS else "fails" if lo > a + EPS else "inconclusive",
                                         method=f"cluster bootstrap {n_boot} (questions within language and part; "
                                                "thresholds refit)"))
    return pd.DataFrame(rows)


# ================================================================== 13. label-noise bound for the within-error AUC
NOISE_SIGNALS = ("max_entropy", "mean_entropy", "perplexity", "probe_en")


def judge_rates(judge_csv: Path) -> pd.DataFrame:
    """P(human correct | auto wrong) and P(human wrong | auto correct) per pass (pooled over languages and per
    language), population-weighted by the sample weights; Beta(k+.5, n-k+.5) on the unweighted counts for draws."""
    j = pd.read_csv(judge_csv)
    j = j[j.human_correct.notna()]
    rows = []
    for l in ["all", *[x for x in LANG_ORDER if x in set(j.lang)]]:
        g = j if l == "all" else j[j.lang == l]
        for p in ("closed_book", "rag"):
            gp = g[g["pass"] == p]
            for kind, auto, flip_to in (("fn", 0, 1), ("fp", 1, 0)):
                x = gp[gp.auto_in_acc == auto]
                k = int((x.human_correct == flip_to).sum())
                w = x.weight.to_numpy(float)
                rate_w = float(np.average(x.human_correct == flip_to, weights=w)) if len(x) else np.nan
                rows.append(dict(lang=l, pass_=p, kind=kind, n=len(x), k=k, rate_unweighted=k / len(x) if len(x) else np.nan,
                                 rate_weighted=rate_w))
    return pd.DataFrame(rows).rename(columns={"pass_": "pass"})


def judge_csvs(judge_csv: Path) -> dict:
    """Human-label files per model: the Qwen2.5-7B sample, plus judge_check_<model>.csv beside it if present
    (written by analysis/annotation_kit.py score)."""
    out = {"qwen2.5-7b": Path(judge_csv)}
    for f in Path(judge_csv).parent.glob("judge_check_*.csv"):
        out[f.stem.removeprefix("judge_check_")] = f
    return out


def label_noise(frames: dict, judge_csv: Path, n_sim: int = B, seed: int = SEED) -> pd.DataFrame:
    """P1-4. Three views of how far matcher noise could move the within-error AUC (helps vs useless):
    auc_disattenuated: class-conditional noise (missed correct RAG answers behave like true helps) -> AUC moves away
      from .5 by the factor 1 / (1 - e_n - e_p); CI from Beta draws of the rates.
    auc_sim_*: score-independent noise (the relabelled rows are random rows): re-draw both passes' correctness with
      the human-estimated flip rates (pass-specific), recompute labels and AUC (n_sim draws).
    auc_adversarial_*: move the expected number of useless->helps and helps->useless rows choosing the rows that
      push the AUC furthest up or down (worst case, not a plausible scenario).
    judge_subset rows: AUC on the human-labelled questions with automatic vs human-substituted labels."""
    if not Path(judge_csv).exists():
        return pd.DataFrame()
    J = judge_csvs(judge_csv)
    rows = []
    RA, DRAWS = {}, {}
    rng = np.random.default_rng(seed)
    for jm, f in J.items():
        R = judge_rates(f)
        rows += [dict(part="rates", model=jm, **r) for r in R.to_dict("records")]
        RA[jm] = R[R.lang == "all"].set_index(["pass", "kind"])
        # one draw of the four rates per simulation (Beta on unweighted counts, rescaled to the weighted point rate)
        DRAWS[jm] = {}
        for (p, kd), r in RA[jm].iterrows():
            b = rng.beta(r.k + .5, r.n - r.k + .5, n_sim)
            DRAWS[jm][(p, kd)] = np.clip(b * (r.rate_weighted / max(r.rate_unweighted, 1e-9)), 0, 1) if r.k else b
    for m, df in frames.items():
        src = m if m in J else "qwen2.5-7b"
        ra, draws = RA[src], DRAWS[src]
        d = labelled(df)
        for l in _langs(d):
            g = d[d.lang == l]
            cb, rag = g.cb_in_acc.to_numpy(float) == 1, g.rag_in_acc.to_numpy(float) == 1
            U1, U2 = rng.random((n_sim, len(g))), rng.random((n_sim, len(g)))
            fcb = np.where(cb, U1 < draws[("closed_book", "fp")][:, None], U1 < draws[("closed_book", "fn")][:, None])
            frg = np.where(rag, U2 < draws[("rag", "fp")][:, None], U2 < draws[("rag", "fn")][:, None])
            cb2, rag2 = cb ^ fcb, rag ^ frg
            pos2, neg2 = ~cb2 & rag2, ~cb2 & ~rag2
            h, u = (~cb & rag), (~cb & ~rag)
            n_up = ra.loc[("rag", "fn")].rate_weighted * u.sum()  # expected useless -> helps (RAG answer missed)
            n_dn = ra.loc[("rag", "fp")].rate_weighted * h.sum()  # expected helps -> useless (false RAG credit)
            for sig in [s for s in NOISE_SIGNALS if f"score__{s}" in g]:
                s = g[f"score__{sig}"].to_numpy(float)
                ok = ~np.isnan(s)
                obs = auc_pt(h & ok, u & ok, np.nan_to_num(s))
                sim = np.array([auc_pt(pos2[i] & ok, neg2[i] & ok, np.nan_to_num(s)) for i in range(n_sim)])
                # adversarial: move round(n_up) useless rows to helps and round(n_dn) helps rows to useless,
                # choosing the rows that push the AUC furthest up / down
                adv = {}
                for direction in ("up", "down"):
                    hh, uu = (h & ok).copy(), (u & ok).copy()
                    order_u = np.argsort(np.where(uu, s, np.nan))  # NaN last
                    order_h = np.argsort(np.where(hh, s, np.nan))
                    nu, nh = int(round(n_up)), int(round(n_dn))
                    cu = order_u[:uu.sum()]
                    ch = order_h[:hh.sum()]
                    mv_u = cu[-nu:] if direction == "up" else cu[:nu]  # high-score useless -> helps raises AUC
                    mv_h = ch[:nh] if direction == "up" else ch[-nh:]  # low-score helps -> useless raises AUC
                    if nu:
                        uu[mv_u], hh[mv_u] = False, True
                    if nh:
                        hh[mv_h], uu[mv_h] = False, True
                    adv[direction] = auc_pt(hh, uu, np.nan_to_num(s))
                # scenario A (class-conditional noise: hidden helps score like helps): AUC_obs - .5 =
                # (AUC_true - .5)(1 - e_n - e_p), e_n = share of observed useless truly helps, e_p = share of
                # observed helps truly useless
                e_n = draws[("rag", "fn")] * (1 - draws[("closed_book", "fn")])
                e_p = draws[("rag", "fp")]
                dis = .5 + (obs - .5) / (1 - e_n - e_p)
                en0 = ra.loc[("rag", "fn")].rate_weighted * (1 - ra.loc[("closed_book", "fn")].rate_weighted)
                dis0 = .5 + (obs - .5) / (1 - en0 - ra.loc[("rag", "fp")].rate_weighted)
                rows.append(dict(part="within_err_auc", model=m, lang=l, signal=sig, n_helps=int(h.sum()),
                                 n_useless=int(u.sum()), auc_observed=obs, auc_disattenuated=float(dis0),
                                 auc_disatt_lo=_q(dis, .025), auc_disatt_hi=_q(dis, .975),
                                 auc_sim_mean=float(np.nanmean(sim)),
                                 auc_sim_lo=_q(sim, .025), auc_sim_hi=_q(sim, .975),
                                 shift_sim_mean=float(np.nanmean(sim)) - obs,
                                 max_abs_shift_sim_95=float(np.nanquantile(np.abs(sim - obs), .95)),
                                 n_moved_useless_to_helps=int(round(n_up)), n_moved_helps_to_useless=int(round(n_dn)),
                                 auc_adversarial_up=adv["up"], auc_adversarial_down=adv["down"],
                                 rates_from=f"{src} human labels (all languages pooled)" +
                                            ("" if src == m else "; applied to this model unverified")))
    # within-error AUC on the human-labelled questions themselves (one pass human, the other automatic)
    j = pd.read_csv(judge_csv)
    j = j[j.human_correct.notna()]
    if "qwen2.5-7b" in frames:
        d = labelled(frames["qwen2.5-7b"]).set_index("id")
        for l in ["all", *_langs(j)]:
            g = j if l == "all" else j[j.lang == l]
            g = g[g.id.isin(d.index)].drop_duplicates("id")
            cb = d.loc[g.id, "cb_in_acc"].to_numpy(float)
            rg = d.loc[g.id, "rag_in_acc"].to_numpy(float)
            hc = g.human_correct.to_numpy(float)
            is_cb = (g["pass"] == "closed_book").to_numpy()
            cbh, rgh = np.where(is_cb, hc, cb), np.where(is_cb, rg, hc)
            for sig in [s for s in NOISE_SIGNALS if f"score__{s}" in d]:
                s = np.nan_to_num(d.loc[g.id, f"score__{sig}"].to_numpy(float))
                ra_, rh_ = auc_pt((cb == 0) & (rg == 1), (cb == 0) & (rg == 0), s), \
                    auc_pt((cbh == 0) & (rgh == 1), (cbh == 0) & (rgh == 0), s)
                rows.append(dict(part="judge_subset", model="qwen2.5-7b", lang=l, signal=sig, n_questions=len(g),
                                 n_helps=int(((cbh == 0) & (rgh == 1)).sum()), n_useless=int(((cbh == 0) & (rgh == 0)).sum()),
                                 auc_observed=ra_, auc_human=rh_))
    return pd.DataFrame(rows)


# ================================================================== 14. per-language Learn-then-Test
def ltt_threshold(scores, helps, alpha: float, delta: float = 0.1) -> float:
    """Vectorised copy of src.baselines.global_conformal.ltt_threshold (risk=fnr): binomial p-value for
    H0: miss(tau) > alpha at each candidate (positive scores, ascending), fixed-sequence; first non-rejection stops."""
    s = np.asarray(scores, float)
    h = np.asarray(helps).astype(bool)
    sp = np.sort(s[h & ~np.isnan(s)])
    n = len(sp)
    if n == 0:
        return -np.inf
    k = np.searchsorted(sp, sp, side="right")
    p = binom.cdf(k, n, alpha)
    bad = np.flatnonzero(p > delta)
    stop = bad[0] if len(bad) else n
    return float(sp[stop - 1]) if stop > 0 else -np.inf


LTT_SETTINGS = [("full_lang", "gate_lang"), ("en_gate+lang_thr", "gate_en"), ("lang_thr:max_entropy", "max_entropy")]


def ltt_table(df: pd.DataFrame, alphas=ALPHAS, delta: float = .1, reps: int = G.REPS, seed: int = SEED) -> pd.DataFrame:
    settings = [x for x in LTT_SETTINGS if f"score__{x[1]}" in df]
    A = G._arrays(df, sorted({s for _, s in settings}))
    rng = np.random.default_rng(seed)
    parts = [{l: A[l]["is_cal"] for l in A}]
    for _ in range(reps):
        cal_idx = {}
        for l in A:
            m = np.zeros(len(A[l]["helps"]), bool)
            m[rng.permutation(len(m))[:A[l]["n_cal"]]] = True
            cal_idx[l] = m
        parts.append(cal_idx)
    res = {}
    for i, ci in enumerate(parts):
        for l in A:
            c, te = ci[l], ~ci[l]
            h = A[l]["helps"]
            for a in alphas:
                for name, sc in settings:
                    s = A[l]["s"][sc]
                    ok = ~np.isnan(s[c])
                    for meth, tau in (("crc", crc_threshold(s[c][ok], h[c][ok], a)),
                                      ("ltt", ltt_threshold(s[c], h[c], a, delta))):
                        r = np.where(np.isnan(s[te]), np.inf, s[te]) > tau
                        ht = h[te]
                        res.setdefault((name, l, a, meth), []).append(
                            ((~r[ht]).mean() if ht.any() else np.nan, r.mean(),
                             np.where(r, A[l]["rag"][te], A[l]["cb"][te]).mean(), tau, int(h[c].sum())))
    rows = []
    for (name, l, a, meth), v in res.items():
        v = np.array(v, float)
        f = v[1:, 0]
        f = f[~np.isnan(f)]
        rows.append(dict(setting=name, lang=l, alpha=a, delta=delta, method=meth, n_cal_pos=int(v[0, 4]),
                         tau=v[0, 3], fixed_miss=v[0, 0], fixed_budget=v[0, 1], fixed_acc=v[0, 2],
                         resplit_miss_mean=float(f.mean()), resplit_miss_q95=_q(f, .95),
                         resplit_p_miss_gt_alpha=float((f > a + EPS).mean()), resplit_budget_mean=float(v[1:, 1].mean()),
                         resplit_acc_mean=float(v[1:, 2].mean()),
                         resplit_frac_always=float(np.isinf(v[1:, 3]).mean()), n_resplits=reps))
    t = pd.DataFrame(rows)
    crc = t[t.method == "crc"].set_index(["setting", "lang", "alpha"])
    t["budget_cost_vs_crc"] = [x.resplit_budget_mean - crc.loc[(x.setting, x.lang, x.alpha)].resplit_budget_mean
                               for x in t.itertuples()]
    t["acc_change_vs_crc"] = [x.resplit_acc_mean - crc.loc[(x.setting, x.lang, x.alpha)].resplit_acc_mean
                              for x in t.itertuples()]
    return t


# ================================================================== 15. cost: tokens, search time, break-even
COST_SETTINGS = ["never", "always", "full_lang", "en_gate+lang_thr", "en_only", "pooled+global", "lang_thr:max_entropy",
                 "en_thr:max_entropy", "oracle"]
SCORE_OF = {"full_lang": "gate_lang", "en_gate+lang_thr": "gate_en", "en_only": "gate_en", "pooled+global": "gate_pooled",
            "pooled+mondrian": "gate_pooled", "lang_thr:max_entropy": "max_entropy", "en_thr:max_entropy": "max_entropy",
            "oracle": "oracle", "never": "", "always": ""}
LAMBDAS = np.round(np.arange(0, 0.505, 0.01), 3)


def _tok(toks, ids, kind, p):
    T = toks.reindex(ids)
    return T[(kind, p)].to_numpy(float) if (kind, p) in T.columns else np.full(len(ids), np.nan)


def _nanmean(x):
    x = np.asarray(x, float)
    return float(np.nanmean(x)) if np.isfinite(x).any() else np.nan


def _div(a, b):
    return float(a) / float(b) if b and np.isfinite(b) else np.nan


def pass_tokens(results: Path, model: str, langs) -> pd.DataFrame:
    rows = []
    for l in langs:
        for p in ("closed_book", "translated", "rag"):
            f = Path(results) / model / l / f"{p}.jsonl"
            if f.exists():
                for r in read_jsonl(f):
                    rows.append(dict(lang=l, id=r["id"], pass_=p, prompt=r.get("n_prompt_tokens", np.nan),
                                     gen=len(r.get("token_ids") or r.get("tokens") or [])))
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t = t.drop_duplicates(["lang", "id", "pass_"], keep="last")
    return t.pivot_table(index="id", columns="pass_", values=["prompt", "gen"])


def search_seconds(timing_csv: Path) -> dict:
    if not Path(timing_csv).exists():
        return {}
    t = pd.read_csv(timing_csv)
    return t.groupby("lang").search_s.mean().to_dict()


def _policy_cost(setting, lang, ids, ret, toks, info, lat, srch):
    sc = SCORE_OF.get(setting, "")
    x = setting not in ("never", "always", "oracle") and X._uses_xling(sc, info, lang)
    always = setting == "always"
    s_used = always or (setting not in ("never", "oracle") and X._uses_bm25(sc, info))
    g = lambda kind, p: _tok(toks, ids, kind, p)  # noqa: E731
    r = ret.astype(float)
    if always:
        pt, gt = g("prompt", "rag"), g("gen", "rag")
    else:
        tr_p, tr_g = (g("prompt", "translated"), g("gen", "translated")) if x else (0.0, 0.0)
        pt = g("prompt", "closed_book") + tr_p + r * g("prompt", "rag")
        gt = g("gen", "closed_book") + tr_g + r * g("gen", "rag")
    L = lat.reindex(ids)
    col = lambda c: L[c].to_numpy(float) if c in L else np.full(len(ids), np.nan)  # noqa: E731
    cbl, rgl = col("cb_latency"), col("rag_latency")
    trl = np.nan_to_num(col("tr_latency")) if x else 0
    gen_lat = rgl if always else cbl + trl + r * rgl
    searches = 1.0 if s_used else r.mean()
    return dict(uses_xling=bool(x), search_calls=searches, passage_injection_rate=r.mean() if not always else 1.0,
                lm_calls=1.0 if always else float((1 + x + r).mean()),
                prompt_tokens=_nanmean(pt), gen_tokens=_nanmean(gt),
                total_tokens=_nanmean(pt + gt), latency_gen_s=_nanmean(gen_lat),
                search_s_per_query=srch, latency_with_search_s=_nanmean(gen_lat) + searches * srch)


def cost_tables(df, info, results, model, cf, timing_csv, alphas=ALPHAS, risk="fnr", n_boot: int = B, seed: int = SEED):
    d = labelled(df).set_index("id")
    toks = pass_tokens(results, model, _langs(d))
    if toks is None or len(toks) == 0:
        return pd.DataFrame(), pd.DataFrame()
    ss = search_seconds(timing_csv)
    _, dec_fixed = X.settings_table(df, info, alphas, risk)
    decs = {"test": {k: v for k, v in dec_fixed.items()}}
    if cf:
        decs["crossfit"] = cf["decisions"]
    rows, be = [], []
    rng = np.random.default_rng(seed)
    for id_set, dec in decs.items():
        for a in alphas:
            for l in _langs(d):
                C = {}
                for s in COST_SETTINGS:
                    if (a, l, s) not in dec:
                        continue
                    ids, corr, ret = dec[(a, l, s)]
                    c = _policy_cost(s, l, ids, ret, toks, info, d, ss.get(l, np.nan))
                    c.update(acc=float(np.mean(corr)), n=len(ids))
                    C[s] = (c, corr.astype(float), ret.astype(float))
                    rows.append(dict(id_set=id_set, alpha=a, lang=l, setting=s, **c))
                if "always" not in C:
                    continue
                ca = C["always"][0]
                for r_ in rows[-len(C):]:
                    r_.update(prompt_tokens_ratio_vs_always=_div(r_["prompt_tokens"], ca["prompt_tokens"]),
                              total_tokens_ratio_vs_always=_div(r_["total_tokens"], ca["total_tokens"]),
                              latency_with_search_ratio_vs_always=_div(r_["latency_with_search_s"], ca["latency_with_search_s"]),
                              passage_tokens_per_question=_nanmean(
                                  _tok(toks, dec[(a, l, "always")][0], "prompt", "rag") -
                                  _tok(toks, dec[(a, l, "always")][0], "prompt", "closed_book")))
                if a != 0.2:
                    continue
                n = C["always"][0]["n"]
                idx = rng.integers(0, n, (n_boot, n))
                for s, (c, corr, ret) in C.items():
                    for kind, cost_p, cost_a in (("passage_injection", c["passage_injection_rate"], 1.0),
                                                 ("prompt_tokens_rel", _div(c["prompt_tokens"], ca["prompt_tokens"]), 1.0)):
                        for lam in LAMBDAS:
                            be.append(dict(id_set=id_set, alpha=a, lang=l, setting=s, cost=kind, lam=lam,
                                           utility=c["acc"] - lam * cost_p,
                                           utility_minus_always=(c["acc"] - lam * cost_p) - (ca["acc"] - lam * cost_a)))
                        if s == "always":
                            continue
                        dacc = C["always"][1].mean() - corr.mean()
                        dcost = cost_a - cost_p
                        bd = (C["always"][1][idx].mean(1) - corr[idx].mean(1)) / dcost if dcost > 1e-9 else np.full(n_boot, np.nan)
                        be.append(dict(id_set=id_set, alpha=a, lang=l, setting=s, cost=kind, lam=np.nan,
                                       acc_always_minus_policy=dacc, cost_saved=dcost,
                                       break_even_lambda=dacc / dcost if dcost > 1e-9 else np.nan,
                                       break_even_lo=_q(bd, .025), break_even_hi=_q(bd, .975),
                                       note="policy beats always-RAG when the price per unit cost exceeds break_even_lambda"
                                            " (negative: policy is cheaper and at least as accurate)"))
    return pd.DataFrame(rows), pd.DataFrame(be)


def tokenizer_check(results: Path, model: str, n: int = 10) -> pd.DataFrame:
    """Re-tokenise n saved closed-book prompts per language with the model's tokenizer (transformers AutoTokenizer,
    local files only, no weights) and compare with the logged n_prompt_tokens."""
    hub = {"qwen2.5-7b": "mlx-community/Qwen2.5-7B-Instruct-4bit", "llama3.1-8b": "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit",
           "qwen2.5-1.5b": "mlx-community/Qwen2.5-1.5B-Instruct-4bit"}
    try:
        from transformers import AutoTokenizer

        from src.generate import build_prompt
        tok = AutoTokenizer.from_pretrained(hub[model], local_files_only=True)
    except Exception as e:  # noqa: BLE001
        return pd.DataFrame([dict(model=model, status=f"skipped: {type(e).__name__}")])
    rows = []
    for l in ("en", "hi", "te", "bn"):
        f = Path(results) / model / l / "closed_book.jsonl"
        if not f.exists():
            continue
        for r in read_jsonl(f)[:n]:
            ids = tok.apply_chat_template(build_prompt(r["question"]), add_generation_prompt=True, tokenize=True)
            ids = ids["input_ids"] if hasattr(ids, "keys") else ids
            rows.append(dict(model=model, lang=l, id=r["id"], logged=r.get("n_prompt_tokens"), retokenised=len(ids)))
    t = pd.DataFrame(rows)
    return t.assign(status="ok", match=t.logged == t.retokenised) if not t.empty else t


# ================================================================== 16. data checks
def _norm():
    from src.loaders import normalize_answer
    return normalize_answer


def recall_truncation(data: Path, hits_dir: Path, langs=("en", "hi", "te", "bn")) -> pd.DataFrame:
    from src.generate import PASSAGE_MAX_CHARS
    N = _norm()
    rows = []
    for l in langs:
        p, q = Path(hits_dir) / f"{l}.jsonl", Path(data) / f"{l}.jsonl"
        if not p.exists() or not q.exists():
            continue
        cache = {r["id"]: r for r in read_jsonl(p)}
        qs = [r for r in read_jsonl(q) if r["id"] in cache]
        for sub in ("native", "parallel"):
            for gold in ("all", "ok"):
                rs = [r for r in qs if r.get("subset") == sub and (gold == "all" or sub == "native" or r.get("gold_flag") == "ok")]
                full = trunc = 0
                for r in rs:
                    hits = cache[r["id"]]["hits"]
                    tf = N(" ".join(h["title"] + " " + h["text"] for h in hits))
                    tt = N(" ".join(h["title"] + " " + (h["text"] or "")[:PASSAGE_MAX_CHARS] for h in hits))
                    ans = [N(a) for a in r["answers"] if N(a)]
                    full += any(a in tf for a in ans)
                    trunc += any(a in tt for a in ans)
                rows.append(dict(check="recall_top5_truncation", lang=l, subset=sub, rows=f"gold_{gold}", n=len(rs),
                                 value=trunc / len(rs) if rs else np.nan, value_ref=full / len(rs) if rs else np.nan,
                                 k_value=trunc, k_ref=full,
                                 note=f"answer string in top-5 title+text truncated to {PASSAGE_MAX_CHARS} chars (value) "
                                      "vs full passage (value_ref; = results/bm25_answer_recall.csv for gold_all)"))
    return pd.DataFrame(rows)


def data_checks(model: str, df: pd.DataFrame, df_all: pd.DataFrame | None, n_boot: int = B, seed: int = SEED) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(seed)
    if df_all is not None and "gold_flag" in df_all:
        d = df_all[(df_all.subset == "parallel") & df_all.cb_in_acc.notna()]
        for l in _langs(d):
            g = d[d.lang == l]
            kept = g[g.gold_flag == "ok"]
            for flag, dr in (("dropped (any)", g[g.gold_flag != "ok"]),
                             *[(f"dropped ({f})", g[g.gold_flag == f]) for f in sorted(set(g.gold_flag) - {"ok"})]):
                for col in ("cb_in_acc", "rag_in_acc", "helps"):
                    if col not in g or dr.empty:
                        continue
                    a, b = kept[col].dropna().to_numpy(float), dr[col].dropna().to_numpy(float)
                    bs = a[rng.integers(0, len(a), (n_boot, len(a)))].mean(1) - b[rng.integers(0, len(b), (n_boot, len(b)))].mean(1)
                    rows.append(dict(check=f"parallel_kept_vs_dropped:{col}", model=model, lang=l, subset="parallel",
                                     rows=flag, n=len(b), n_ref=len(a), value=b.mean(), value_ref=a.mean(),
                                     diff=a.mean() - b.mean(), lo=_q(bs, .025), hi=_q(bs, .975),
                                     note="value = dropped, value_ref = kept, diff = kept - dropped"))
    d = labelled(df)
    for l in _langs(d):
        g = d[d.lang == l]
        for p in ("cb", "rag", "tr"):
            if f"{p}_n_tokens" not in g or g[f"{p}_n_tokens"].isna().all():
                continue
            nt = g[f"{p}_n_tokens"].dropna()
            cap = g["max_tokens"].dropna().iloc[0] if "max_tokens" in g and g["max_tokens"].notna().any() else 64
            rows.append(dict(check=f"answer_tokens:{p}", model=model, lang=l, subset="all", n=len(nt), value=nt.mean(),
                             value_ref=nt.median(), k_value=int((nt >= cap).sum()),
                             note=f"mean generated tokens (value), median (value_ref), at the {int(cap)}-token cap (k_value)"))
            ok = g[f"{p}_in_acc"] == 1
            if f"{p}_in_acc_strict" in g and ok.any():
                dep = ok & (g[f"{p}_in_acc_strict"] != 1)
                rows.append(dict(check=f"robust_match_dependence:{p}", model=model, lang=l, subset="all", n=int(ok.sum()),
                                 value=float(dep.sum() / ok.sum()), k_value=int(dep.sum()),
                                 note="share of correct answers (robust In-Accuracy) not correct under strict matching"))
    return pd.DataFrame(rows)


# ================================================================== 17. policy ranking under BGE-M3 reranking
def dense_frame(df: pd.DataFrame, results: Path, model: str) -> pd.DataFrame | None:
    from src.evaluate import gain_label, score_row
    d = labelled(df)
    d = d[d.split.isin(["cal", "test"])].copy()
    alt = {}
    for l in _langs(d):
        f = Path(results) / model / l / "rag_dense.jsonl"
        if not f.exists():
            return None
        alt.update({r["id"]: r for r in read_jsonl(f)})
    if not set(d.id) <= set(alt):
        return None
    d["rag_in_acc"] = [score_row({**alt[i], "answers": a}, ae)["in_acc"] for i, a, ae in zip(d.id, d.answers, d.answers_en)]
    d["label"] = [gain_label(c, r) for c, r in zip(d.cb_in_acc, d.rag_in_acc)]
    d["helps"] = (d.label == "helps").astype(float)
    d["score__oracle"] = d["label"].map({"helps": 3, "useless": 1, "wasted": 1, "hurts": 0}).astype(float)
    return d


def policy_ranking_dense(frames: dict, results: Path, alpha: float = 0.2, reps: int = G.REPS, seed: int = SEED):
    from analysis import referee as RF
    out = []
    draws_b, draws_d = {}, {}
    for m in [x for x in MAIN if x in frames]:
        dd = dense_frame(frames[m], results, m)
        if dd is None:
            out.append(pd.DataFrame([dict(model=m, retriever="bge_m3_rerank", status="skipped: rag_dense incomplete")]))
            continue
        draws_d[m] = RF.resplit_draws(dd, (alpha,), reps, seed)
        draws_b[m] = RF.resplit_draws(frames[m], (alpha,), reps, seed)
        d0 = labelled(frames[m])
        d0 = d0[d0.split.isin(["cal", "test"])]
        for l in _langs(dd):
            a, b = dd[dd.lang == l], d0[d0.lang == l]
            out.append(pd.DataFrame([dict(model=m, lang=l, scope="labels", retriever=r, n=len(x), helps=x.helps.mean(),
                                          hurts=float((x.label == "hurts").mean()), always_acc=x.rag_in_acc.mean(),
                                          oracle_acc=float(np.maximum(x.cb_in_acc, x.rag_in_acc).mean()),
                                          never_acc=x.cb_in_acc.mean()) for r, x in (("bm25", b), ("bge_m3_rerank", a))]))
    for r, dr in (("bm25", draws_b), ("bge_m3_rerank", draws_d)):
        if dr:
            out.append(RF.policy_ranking(dr, None, alpha).assign(retriever=r))
    t = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    return t


# ================================================================== 18. pooled RQ1 contrasts
DECOMP_SIGNALS = ("max_entropy", "mean_entropy", "perplexity", "probe_en")


def rq1_pooled(frames: dict, n_boot: int = B, seed: int = SEED) -> pd.DataFrame:
    ms = [m for m in MAIN if m in frames]
    if not ms:
        return pd.DataFrame()
    D = {m: labelled(frames[m]) for m in ms}
    langs = _langs(D[ms[0]])
    if "en" not in langs:
        return pd.DataFrame()
    keys = {l: qkey(D[ms[0]][D[ms[0]].lang == l]).tolist() for l in langs}
    kr = _key_rows(keys, np.random.default_rng(seed), n_boot)
    V = {}  # (m, l, sig) -> dict(all, hu, hc, w) point and boot
    for m in ms:
        for l in langs:
            g = D[m][D[m].lang == l]
            assert qkey(g).tolist() == keys[l], "question order differs across models"
            pos = g.helps.to_numpy(bool)
            corr = (g.cb_wrong == 0).to_numpy()
            usel = (g.label == "useless").to_numpy()
            idx, val = kr[l]
            nc = (corr[idx] & val).sum(1)
            nu = (usel[idx] & val).sum(1)
            for sig in [s for s in DECOMP_SIGNALS if f"score__{s}" in g]:
                s = np.nan_to_num(g[f"score__{sig}"].to_numpy(float), nan=-np.inf)
                V[(m, l, sig)] = dict(
                    all=(auc_pt(pos, ~pos, s), boot_auc(pos, ~pos, s, idx, val)),
                    hu=(auc_pt(pos, usel, s), boot_auc(pos, usel, s, idx, val)),
                    hc=(auc_pt(pos, corr, s), boot_auc(pos, corr, s, idx, val)),
                    w=(corr.sum() / max(1, corr.sum() + usel.sum()), nc / np.maximum(1, nc + nu)))
    rows = []
    shares_pt, shares_b = [], []
    for m in ms:
        for l in [x for x in langs if x != "en"]:
            for sig in DECOMP_SIGNALS:
                if (m, l, sig) not in V:
                    continue
                v, e = V[(m, l, sig)], V[(m, "en", sig)]
                gap_p, gap_b = v["all"][0] - e["all"][0], v["all"][1] - e["all"][1]
                std_p = e["w"][0] * v["hc"][0] + (1 - e["w"][0]) * v["hu"][0]
                std_b = e["w"][1] * v["hc"][1] + (1 - e["w"][1]) * v["hu"][1]
                with np.errstate(invalid="ignore", divide="ignore"):
                    shares_pt.append((v["all"][0] - std_p) / gap_p)
                    shares_b.append((v["all"][1] - std_b) / gap_b)
    if shares_pt:
        sb = np.nanmedian(np.array(shares_b), axis=0)
        rows.append(dict(part="composition_share_median", model="+".join(ms), lang="indic", target="gain_all",
                         n_cells=len(shares_pt), value=float(np.nanmedian(shares_pt)), lo=_q(sb, .025), hi=_q(sb, .975),
                         note="median over all model x Indic language x signal cells (subset all), no selection on "
                              "significance; CI: cluster bootstrap over question keys, same draws for both models"))
    for l in [x for x in langs if x != "en"]:
        for tgt, lab in (("all", "gain_all"), ("hu", "within_err"), ("hc", "helps_vs_correct")):
            cells = [(m, sig) for m in ms for sig in DECOMP_SIGNALS if (m, l, sig) in V]
            pt = np.mean([V[(m, l, s)][tgt][0] - V[(m, "en", s)][tgt][0] for m, s in cells])
            bs = np.nanmean(np.array([V[(m, l, s)][tgt][1] - V[(m, "en", s)][tgt][1] for m, s in cells]), axis=0)
            rows.append(dict(part="model_pooled_contrast", model="+".join(ms), lang=l, target=lab, n_cells=len(cells),
                             value=float(pt), lo=_q(bs, .025), hi=_q(bs, .975), p_boot=_p(bs),
                             auc_lang=float(np.mean([V[(m, l, s)][tgt][0] for m, s in cells])),
                             auc_en=float(np.mean([V[(m, "en", s)][tgt][0] for m, s in cells])),
                             note="Indic - English AUC averaged over models and the four signals; cluster bootstrap"))
    return pd.DataFrame(rows)


# ================================================================== 22. weighted conformal under native -> parallel shift
W_FEATS = ["bm25_top1", "bm25_gap", "entity_coverage", "entity_coverage_title", "q_len"]


def weighted_crc_threshold(s_cal, h_cal, w_cal, w_test, alpha: float, B_: float = 1.0) -> float:
    """Weighted CRC (Tibshirani et al. 2019 weights in the CRC bound): on positives, normalised weights
    p_i = w_i / (sum_pos w + w_test); choose the largest tau with sum_{i: s_i <= tau} p_i + p_test * B <= alpha.
    w_test is the mean test-point weight (one threshold per language)."""
    s, h, w = np.asarray(s_cal, float), np.asarray(h_cal, bool), np.asarray(w_cal, float)
    ok = h & ~np.isnan(s)
    sp, wp = s[ok], w[ok]
    if not len(sp):
        return -np.inf
    o = np.argsort(sp)
    sp, wp = sp[o], wp[o]
    tot = wp.sum() + w_test
    cum = np.concatenate([[0.0], np.cumsum(wp)]) / tot
    cands = np.concatenate([[-np.inf], sp])
    okc = cum + w_test / tot * B_ <= alpha + 1e-12  # float tolerance at the boundary
    if not okc[0]:
        return -np.inf
    last = np.argmin(okc) - 1 if not okc.all() else len(okc) - 1
    return float(cands[last])


def weighted_shift(df: pd.DataFrame, alphas=ALPHAS, seed: int = SEED) -> pd.DataFrame:
    """Calibrate on native non-train rows, test on parallel non-train rows. Density ratio p_par(x)/p_nat(x) from a
    logistic classifier native-vs-parallel on observable features (BM25 + question-only, no labels), fit on train rows
    of that language. Settings full_lang (gate_lang) and lang_thr:max_entropy."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    d = labelled(df)
    feats = [c for c in W_FEATS if c in d and d[c].notna().any()] + [c for c in d if c.startswith("qtype_")]
    rows = []
    for l in _langs(d):
        g = d[d.lang == l]
        tr = g[g.split == "train"]
        clf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        clf.fit(tr[feats].to_numpy(float), (tr.subset == "parallel").astype(int))
        cal, te = g[(g.split != "train") & (g.subset == "native")], g[(g.split != "train") & (g.subset == "parallel")]
        pc = np.clip(clf.predict_proba(cal[feats].to_numpy(float))[:, 1], 1e-3, 1 - 1e-3)
        pt = np.clip(clf.predict_proba(te[feats].to_numpy(float))[:, 1], 1e-3, 1 - 1e-3)
        prior = (tr.subset == "native").mean() / max((tr.subset == "parallel").mean(), 1e-9)
        wc, wt = pc / (1 - pc) * prior, pt / (1 - pt) * prior
        from sklearn.metrics import roc_auc_score
        dom_auc = roc_auc_score(np.r_[np.zeros(len(pc)), np.ones(len(pt))], np.r_[pc, pt])
        ess = wc[cal.helps.to_numpy(bool)].sum() ** 2 / (wc[cal.helps.to_numpy(bool)] ** 2).sum()
        for a in alphas:
            for name, sc in (("full_lang", "gate_lang"), ("lang_thr:max_entropy", "max_entropy")):
                col = f"score__{sc}"
                s_c, s_t = cal[col].to_numpy(float), te[col].to_numpy(float)
                h_c, h_t = cal.helps.to_numpy(bool), te.helps.to_numpy(bool)
                for meth, tau in (("unweighted", crc_threshold(s_c[~np.isnan(s_c)], h_c[~np.isnan(s_c)], a)),
                                  ("weighted", weighted_crc_threshold(s_c, h_c, wc, float(wt.mean()), a))):
                    r = np.where(np.isnan(s_t), np.inf, s_t) > tau
                    k = int((~r[h_t]).sum())
                    lo, hi = clopper_pearson(k, int(h_t.sum())) if h_t.any() else (np.nan, np.nan)
                    rows.append(dict(lang=l, alpha=a, setting=name, method=meth, tau=tau, n_cal=len(cal),
                                     n_cal_pos=int(h_c.sum()), ess_cal_pos=float(ess), n_test=len(te),
                                     n_test_pos=int(h_t.sum()), n_missed=k, miss=k / h_t.sum() if h_t.any() else np.nan,
                                     miss_lo=lo, miss_hi=hi, within_alpha=bool(h_t.any() and k / h_t.sum() <= a + EPS),
                                     budget=r.mean(), acc=np.where(r, te.rag_in_acc, te.cb_in_acc).mean(),
                                     domain_auc=dom_auc, features="+".join(feats)))
    return pd.DataFrame(rows)


# ================================================================== driver
def compute(model: str, df: pd.DataFrame, hidden: dict, info: dict, df_all: pd.DataFrame | None = None,
            alphas=ALPHAS, risk: str = "fnr", n_boot: int = B, seed: int = SEED, items=None, results: Path = Path("results"),
            timing_csv: Path = Path(TIMING), nested_outer: int = B) -> dict:
    items = set(items or ["11", "12", "13", "14", "15", "16", "17", "18", "22"])
    T = {}
    tag = lambda t: t if t is None or t.empty else t.assign(model=model)[["model", *[c for c in t if c != "model"]]]  # noqa: E731
    cf = None
    if "11" in items or "15" in items:
        print(f"[{model}] panel 11: cross-fitting (K={K})")
        cf = crossfit(df, hidden, alphas, risk, K, seed)
        cf["fixed_info"] = info
    if "11" in items:
        a, dif = crossfit_auc(df, cf, n_boot, seed)
        st, pr = crossfit_settings(df, cf, alphas, risk, n_boot, seed)
        T.update(crossfit_auc=tag(a), crossfit_auc_diff=tag(dif), crossfit_settings=tag(st), crossfit_paired=tag(pr),
                 crossfit_budget_auc=tag(crossfit_budget_auc(df, cf, n_boot, seed)))
    if "12" in items and model in MAIN:
        print(f"[{model}] panel 12: nested re-split CIs, shift cells")
        T["guarantee_ci"] = tag(pd.concat([nested_resplit(df, alphas, risk, nested_outer, 50, 200, seed),
                                           shift_cells(df, alphas, risk)], ignore_index=True))
    if "14" in items and model in MAIN:
        print(f"[{model}] panel 14: per-language LTT")
        T["ltt_lang"] = tag(ltt_table(df, alphas, .1, G.REPS, seed))
    if "15" in items:
        print(f"[{model}] panel 15: tokens, search time, break-even")
        ct, be = cost_tables(df, info, results, model, cf, timing_csv, alphas, risk, n_boot, seed)
        T.update(cost_tokens=tag(ct), break_even=tag(be), tokenizer_check=tokenizer_check(results, model))
    if "16" in items:
        T["data_checks"] = data_checks(model, df, df_all, n_boot, seed)
    if "22" in items and model in MAIN:
        T["weighted_conformal"] = tag(weighted_shift(df, alphas, seed))
    return T


def compute_joint(frames: dict, alphas=ALPHAS, risk="fnr", n_boot: int = B, seed: int = SEED, items=None,
                  results: Path = Path("results"), data: Path = Path("data/processed"),
                  hits_dir: Path = Path("results/cache/bm25"), judge_csv: Path = Path("analysis/judge_check.csv")) -> dict:
    """Analyses that need several models at once."""
    items = set(items or ["12", "13", "16", "17", "18"])
    T = {}
    if "12" in items:
        T["guarantee_ci"] = shift_pooled({m: frames[m] for m in MAIN if m in frames}, alphas, risk, n_boot, seed)
    if "13" in items:
        T["label_noise_bound"] = label_noise({m: frames[m] for m in MAIN if m in frames}, judge_csv, n_boot, seed)
    if "16" in items:
        T["data_checks"] = recall_truncation(data, hits_dir).assign(model="(model-independent)")
    if "17" in items:
        T["policy_ranking_dense"] = policy_ranking_dense(frames, results, 0.2, G.REPS, seed)
    if "18" in items:
        T["rq1_pooled"] = rq1_pooled(frames, n_boot, seed)
    return T


ORDER = {"model": 0, "part": 1, "check": 1, "id_set": 1, "alpha": 2, "lang": 3}


def write_tables(parts: list[dict], tdir: Path):
    names = list(dict.fromkeys(k for p in parts for k in p))
    for n in names:
        ts = [p[n] for p in parts if n in p and p[n] is not None and not p[n].empty]
        if not ts:
            continue
        t = pd.concat(ts, ignore_index=True)
        if n == "break_even":
            sm = t[t.lam.isna()].dropna(axis=1, how="all")
            write(sm, tdir, "break_even_summary", caption="Break-even price per unit cost at which a gate beats always-RAG",
                  tex_df=sm[(sm.id_set == "crossfit") & (sm.cost == "passage_injection")][
                      ["model", "lang", "setting", "acc_always_minus_policy", "cost_saved", "break_even_lambda",
                       "break_even_lo", "break_even_hi"]])
        if n == "tokenizer_check":
            t.to_csv(Path(tdir) / f"{n}.csv", index=False)
            continue
        write(t, tdir, n, caption=n.replace("_", " ") + " (PANEL_REVIEW.md, exploratory)",
              tex_df=_tex(n, t))


def _tex(n, t):
    """Compact LaTeX views; None = full table."""
    if n == "crossfit_settings":
        g = t[(t.alpha == 0.2)]
        return g.assign(acc=[f"{a:.3f} [{b:.3f}, {c:.3f}]" for a, b, c in zip(g.acc, g.acc_lo, g.acc_hi)],
                        budget=g.budget.round(2), miss=[f"{a:.2f} [{b:.2f}, {c:.2f}]" for a, b, c in zip(g.miss, g.miss_lo, g.miss_hi)]
                        )[["model", "lang", "setting", "acc", "budget", "miss", "fixed_acc", "fixed_miss"]]
    if n == "break_even":
        return t[t.lam.isna()][["model", "id_set", "lang", "setting", "cost", "break_even_lambda", "break_even_lo", "break_even_hi"]]
    if n in ("cost_tokens",):
        g = t[(t.alpha == 0.2) & (t.id_set == "test")]
        return g[["model", "lang", "setting", "prompt_tokens", "prompt_tokens_ratio_vs_always", "latency_with_search_s",
                  "latency_with_search_ratio_vs_always"]]
    if n == "label_noise_bound":
        g = t[t.part == "within_err_auc"]
        return g[["model", "lang", "signal", "auc_observed", "auc_sim_mean", "auc_sim_lo", "auc_sim_hi",
                  "auc_adversarial_down", "auc_adversarial_up"]]
    if n == "guarantee_ci":
        return t[t.part != "shift_cell"][["model", "part", "setting", "lang", "alpha", "miss", "lo", "hi", "verdict"]]
    if n == "ltt_lang":
        return t[["model", "setting", "lang", "alpha", "method", "resplit_miss_mean", "resplit_p_miss_gt_alpha",
                  "resplit_budget_mean", "budget_cost_vs_crc"]]
    return None


def load_frames(args, models):
    """(model -> (df, hidden, info, df_all)) built exactly as analysis/make_all.py does (no LLM)."""
    from analysis import offline_baselines as OB
    from analysis.load import build_frame, filter_gold
    from analysis.make_all import _xling
    from src import evaluate
    evaluate.configure(script_robust=True, accept_en_aliases=True)
    out = {}
    for m in models:
        print(f"[{m}] loading")
        df_all, hid_all = build_frame(Path(args.results), Path(args.data), m, "in_acc", Path(args.hits_dir),
                                      use_consistency=False)
        if df_all.empty or "label" not in df_all:
            continue
        df, hidden = filter_gold(df_all, hid_all, "ok")
        df, _ = _xling(df, None if args.embed_model in (None, "none") else args.embed_model,
                       Path(args.out) / "cache" / f"emb_{m.replace('/', '_')}.npz")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df, info = score_all(df, hidden, args.seed, ablations=False)
        out[m] = (df, hidden, info, df_all)
    return out


def run(frames: dict, args, tdir: Path):
    items = [str(x) for x in args.items]
    parts = []
    for m, (df, hidden, info, df_all) in frames.items():
        parts.append(compute(m, df, hidden, info, df_all, args.alphas, "fnr", args.n_boot, args.seed, items,
                             Path(args.results), Path(args.timing_csv), args.nested_outer))
    parts.append(compute_joint({m: v[0] for m, v in frames.items()}, args.alphas, "fnr", args.n_boot, args.seed, items,
                               Path(args.results), Path(args.data), Path(args.hits_dir), Path(args.judge_csv)))
    write_tables(parts, tdir)
    return parts


def add_args(ap):
    ap.add_argument("--items", nargs="+", default=["11", "12", "13", "14", "15", "16", "17", "18", "22"],
                    help="PANEL_REVIEW.md items to run (analysis/panel.py)")
    ap.add_argument("--timing-csv", default=TIMING,
                    help="per-query BM25 search times from scripts/time_bm25.py")
    ap.add_argument("--judge-csv", default="analysis/judge_check.csv")
    ap.add_argument("--nested-outer", type=int, default=B, help="pool bootstraps for the nested re-split CI (item 12)")
    return ap


def main(argv=None):
    from analysis.frames import add_common_args
    from analysis.load import discover
    ap = add_args(add_common_args(argparse.ArgumentParser(description=__doc__)))
    ap.add_argument("--alphas", type=float, nargs="+", default=list(ALPHAS))
    args = ap.parse_args(argv)
    np.seterr(all="ignore")
    frames = load_frames(args, args.models or list(discover(Path(args.results))))
    run(frames, args, Path(args.out) / "tables")
    print("done")


if __name__ == "__main__":
    main()
