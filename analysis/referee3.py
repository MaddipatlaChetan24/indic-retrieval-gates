"""Referee round 3 (REFEREE_REPORT.md MAJOR 1, MAJOR 2; text-fix checks). Saved outputs only; no LLM is loaded.

    python -m analysis.referee3 --results results --out analysis [--models ...] [--parts A B C]
                                [--seeds 50] [--refit-reps 200]
    # part B in parallel, one process per model, then summarise the per-model caches:
    python -m analysis.referee3 --models qwen2.5-7b --parts B --b-no-summary   (same for llama3.1-8b, qwen2.5-1.5b)
    python -m analysis.referee3 --parts Bsum

A  Accuracy-tuned gates vs Always-RAG (MAJOR 1). Same 5-fold cross-fit as analysis/panel.py (fold seed 13, folds
   over question keys, test = fold k, cal = fold k+1, train = other three; probe, gates refit per fold with
   scoring.score_all). For LAG (gate_lang), the two-part gate (twopart_lang) and max entropy, the threshold is
   chosen on that fold's CALIBRATION rows of the language to maximise In-Accuracy, with the rule of
   src/baselines/tune_thresholds.select_threshold: ties -> lower retrieval rate (candidates: -inf = always
   retrieve, and every distinct cal score; retrieve iff score > tau, as src/conformal). Applied to the held-out
   fold. Sensitivity: max entropy (untrained) tuned on train+cal rows of the fold. Fixed-split version: tuned on
   the original cal rows, evaluated on the test ids of baseline_tuned.csv (X.common_ids).
   vs Always-RAG: paired bootstrap (10,000 resamples of questions, decisions fixed) + exact McNemar; Holm over
   the 18 Indic cells of 7B+8B (3 languages x 3 gates x 2 models) per design.
   -> tables/tuned_gates.csv (cross-fit), tuned_gates_fixed.csv, tuned_gates_curve_max.csv (max over budget of
      the cross-fitted budget curve minus Always-RAG; 1,000 within-fold bootstrap; a max is optimistic),
      tuned_gates_check.csv (CRC alpha=.2 decisions rebuilt here vs crossfit_settings.csv / settings.csv).
B  Refit-aware uncertainty for the LAG - max entropy budget-curve area (MAJOR 2) -> tables/lag_vs_maxent_seeds.csv
   (+ lag_vs_maxent_seeds_reps.csv, one row per seed / replicate).
   (1) fold-seed spread: the cross-fit repeated with fold seeds 1..S (model seed 13 fixed, only the fold
       assignment changes); per cell mean, sd, min, max, share > 0. Fold seed 13 is also run and must equal
       crossfit_budget_auc.csv (column check_seed13).
   (2) refit bootstrap: R replicates; replicate r resamples questions with replacement (parallel items by key,
       jointly in all four languages; native items within their language), draws a new fold seed, and repeats the
       WHOLE cross-fit on the resample (English probe, per-language gates refit in every fold; duplicated
       questions always share a fold; the probe's inner CV and out-of-fold English scores use group-aware splits
       so copies never sit on both sides). Statistic per replicate: fold-size-weighted mean of per-fold
       budget-curve AUC(gate_lang) - AUC(max entropy), as crossfit_budget_auc. 95% percentile interval, share of
       replicates > 0. The same draws are used for every model (replicate rng = default_rng([seed, r])), so
       model-pooled and Indic-pooled rows are computed per replicate.
   Lean refit path (probe_en + per-language LR gate only; identical scores to score_all when no question is
   duplicated, asserted in the seed-13 check).
C  Text-fix checks -> tables/referee3_checks.csv: (i) LAG (and LLM-independent) gain / within-error AUC on the
   151 test rows vs the 313 cal+test rows; (ii) distinct tuned FLARE/DRAGIN cells in baseline_tuned.csv and Holm
   over them; (iii) human-label agreement unweighted vs sampling-weighted (judge_check.csv).

make_all runs A and C (one extra cross-fit per model, ~1 min); B only with --referee3-refit. Part B cost: ~12 s per
lean cross-fit, i.e. ~50 min per model for 1 + 50 + 200 cross-fits (measured with three models in parallel, M5 Pro).
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analysis import experiments as X
from analysis import panel as PN
from analysis import scoring as S
from analysis.experiments import labelled
from analysis.load import LANG_ORDER, read_jsonl
from analysis.referee import holm
from analysis.stats import mcnemar, paired_bootstrap
from analysis.tables import write
from src import probe as P
from src.gate import FAMILIES, feature_columns

SEED = 13
K = 5
MAIN = PN.MAIN
INDIC = PN.INDIC
TUNED = {"full_lang": "gate_lang", "twopart_lang": "twopart_lang", "lang_thr:max_entropy": "max_entropy"}
N_BOOT_10K = 10_000
N_SEEDS = 50
N_REPS = 200
KEEP = ["lang", "id", "subset", "helps", "cb_wrong", "label", "cb_in_acc", "rag_in_acc"]


# ================================================================== shared: cross-fit keeping cal + test rows
def _base(df):
    return df.drop(columns=[c for c in df if c.startswith(("score__", "tp_")) or c in PN.SCORE_COLS])


def crossfit_rows(df, hidden, fold_seed=SEED, model_seed=SEED, k=K, lean=False, groups=None, roles=("cal", "test")):
    """PN.crossfit with the same folds and scoring, but returns every fold's rows of the given roles (cal rows are
    needed to tune thresholds). lean=True scores only probe_en, single signals and gate_lang (lean_score)."""
    base = _base(df)
    fold = PN.assign_folds(base, k, fold_seed).to_numpy()
    out = []
    for f in range(k):
        dk = base.copy()
        dk["split"] = np.where(fold == f, "test", np.where(fold == (f + 1) % k, "cal", "train"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if lean:
                dk = lean_score(dk, hidden, model_seed, groups)
            else:
                dk, _ = S.score_all(dk, hidden, model_seed, ablations=False)
        t = labelled(dk[dk.split.isin(roles)])
        out.append(t[KEEP + ["split"] + [c for c in t if c.startswith("score__")]].assign(fold=f))
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------ lean refit (probe_en + gate_lang)
def _probe_grouped(H, y, langs, splits, groups, seed):
    """src.probe.probe_scores with group-aware inner CV (C selection) and out-of-fold splits."""
    out = np.full(len(H), np.nan)
    m = P.train_mask(langs, splits)
    if m.sum() < 10 or P._min_class(y[m]) < 2:
        return out

    def fit(Hx, yx, gx):
        if P._min_class(yx) >= 6:
            cv = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(Hx, yx, gx))
            clf = LogisticRegressionCV(Cs=P.CS, cv=cv, max_iter=3000, scoring="roc_auc")
        else:
            clf = LogisticRegression(C=0.01, max_iter=3000)
        return make_pipeline(StandardScaler(), clf).fit(Hx, yx)

    Ht, yt, gt = H[m], y[m].astype(int), groups[m]
    out[~m] = fit(Ht, yt, gt).predict_proba(H[~m])[:, 1]
    k = max(2, min(5, P._min_class(yt)))
    oof = np.full(len(Ht), np.nan)
    for tr, te in StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(Ht, yt, gt):
        oof[te] = fit(Ht[tr], yt[tr], gt[tr]).predict_proba(Ht[te])[:, 1]
    out[m] = oof
    return out


def lean_score(dk, hidden, seed=SEED, groups=None):
    """probe_en (as scoring.add_probe), single-signal scores and gate_lang (as scoring.add_gates, LR only)."""
    idx, H = S._stack_hidden(dk, hidden)
    if idx is not None:
        y = dk["helps"].to_numpy(float)[idx]
        ok = ~np.isnan(y)
        args = (np.asarray(H, np.float32)[ok], y[ok].astype(int), dk["lang"].to_numpy()[idx][ok],
                dk["split"].to_numpy()[idx][ok])
        pe = np.full(len(dk), np.nan)
        pe[idx[ok]] = P.probe_scores(*args, seed) if groups is None else \
            _probe_grouped(*args, np.asarray(groups)[idx][ok], seed)
        dk["probe_en"] = pe
    dk = S.add_single_scores(dk)
    train = dk["split"].eq("train")
    fams = [f for f in FAMILIES if feature_columns(dk, [f])]
    en_fams = [f for f in fams if f != "xling"]
    gl = np.full(len(dk), np.nan)
    for l in dk["lang"].unique():
        lm = dk["lang"].eq(l).to_numpy()
        cols = feature_columns(dk, en_fams if l == "en" else fams)
        gl[lm] = S._fit_predict(dk, train & lm, lm, cols, "helps", "lr", seed)[lm]
    dk["score__gate_lang"] = gl
    return dk


# ================================================================== A. accuracy-tuned thresholds
def tune_tau(s, cb, rag):
    """Max accuracy of where(s > tau, rag, cb) over tau in {-inf} U distinct(s); ties -> lower retrieval rate
    (= larger tau). Same rule as src/baselines/tune_thresholds.select_threshold. Returns (tau, cal acc, cal rate)."""
    s = np.where(np.isnan(s), np.inf, np.asarray(s, float))
    cands = np.concatenate([[-np.inf], np.unique(s[np.isfinite(s)])])
    ret = s[None, :] > cands[:, None]
    acc = np.where(ret, rag[None, :], cb[None, :]).mean(1)
    rate = ret.mean(1)
    key = np.lexsort((rate.round(12), -acc.round(12)))
    j = key[0]
    return float(cands[j]), float(acc[j]), float(rate[j])


def _apply(s, tau):
    return np.where(np.isnan(s), np.inf, s) > tau


def _vs_always(c, always, n_boot, seed):
    pb, mc = paired_bootstrap(c, always, n_boot, seed), mcnemar(c, always)
    return dict(diff=pb["diff"], lo=pb["lo"], hi=pb["hi"], p_boot=pb["p"], gate_only=mc["a_only"],
                always_only=mc["b_only"], mcnemar_p=mc["p"])


def crossfit_tuned(R, n_boot=N_BOOT_10K, seed=SEED):
    """R: crossfit_rows output (train + cal + test, full scoring). One row per lang x method; max entropy (untrained,
    so no in-sample bias) is also tuned on the fold's train + cal rows as a sensitivity row."""
    rows, dec = [], {}
    for l in [x for x in LANG_ORDER if x in set(R.lang)]:
        for setting, m in list(TUNED.items()) + [("lang_thr:max_entropy[train+cal]", "max_entropy")]:
            col = f"score__{m}"
            if col not in R:
                continue
            ids, corr, ret, taus, cal_acc, cal_rate = [], [], [], [], [], []
            for f in sorted(R.fold.unique()):
                g = R[(R.lang == l) & (R.fold == f)]
                t = g[g.split == "test"]
                c = g[g.split.isin(["train", "cal"] if setting.endswith("[train+cal]") else ["cal"])]
                tau, ca, cr = tune_tau(*_cal_arrays(c, col))
                r = _apply(t[col].to_numpy(float), tau)
                ids.append(t.id.to_numpy())
                corr.append(np.where(r, t.rag_in_acc, t.cb_in_acc).astype(float))
                ret.append(r)
                taus.append(tau), cal_acc.append(ca), cal_rate.append(cr)
            ids, corr, ret = map(np.concatenate, (ids, corr, ret))
            H = R[(R.lang == l) & (R.split == "test")].set_index("id").loc[ids]
            always = H.rag_in_acc.to_numpy(float)
            dec[(l, setting)] = (ids, corr, ret)
            rows.append(dict(lang=l, setting=setting, score=m,
                             tune_rows="train+cal" if setting.endswith("[train+cal]") else "cal", n=len(ids),
                             retr_rate=ret.mean(), acc=corr.mean(), always_acc=always.mean(),
                             never_acc=H.cb_in_acc.mean(), oracle_acc=np.maximum(H.cb_in_acc, H.rag_in_acc).mean(),
                             hurts_rate=(H.label == "hurts").mean(), helps_rate=H.helps.astype(bool).mean(),
                             miss=float((~ret[H.helps.to_numpy(bool)]).mean()),
                             folds_always=int(np.sum(np.isneginf(taus))), cal_acc_mean=float(np.mean(cal_acc)),
                             cal_retr_rate_mean=float(np.mean(cal_rate)),
                             taus=";".join(f"{x:.4g}" for x in taus), **_vs_always(corr, always, n_boot, seed)))
    return pd.DataFrame(rows), dec


def _cal_arrays(c, col):
    return c[col].to_numpy(float), c.cb_in_acc.to_numpy(float), c.rag_in_acc.to_numpy(float)


def fixed_tuned(df, test_ids: dict | None, n_boot=N_BOOT_10K, seed=SEED):
    """Original split: tune on cal rows (all of that language's cal rows), evaluate on test_ids (baseline_tuned ids)."""
    d = labelled(df)
    rows = []
    for l in [x for x in LANG_ORDER if x in set(d.lang)]:
        c = d[(d.lang == l) & (d.split == "cal")]
        t = d[(d.lang == l) & (d.split == "test")]
        if test_ids and l in test_ids:
            t = t[t.id.isin(test_ids[l])]
        t = t.sort_values("id")
        always = t.rag_in_acc.to_numpy(float)
        for setting, m in TUNED.items():
            col = f"score__{m}"
            if col not in d:
                continue
            tau, ca, cr = tune_tau(*_cal_arrays(c, col))
            r = _apply(t[col].to_numpy(float), tau)
            corr = np.where(r, t.rag_in_acc, t.cb_in_acc).astype(float)
            rows.append(dict(lang=l, setting=setting, score=m, tune_rows="cal", n_cal=len(c), n=len(t), tau=tau,
                             cal_acc=ca, cal_retr_rate=cr, retr_rate=r.mean(), acc=corr.mean(),
                             always_acc=always.mean(), miss=float((~r[t.helps.to_numpy(bool)]).mean()),
                             **_vs_always(corr, always, n_boot, seed)))
    return pd.DataFrame(rows)


def add_holm_main(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    fam = t.model.isin(MAIN) & t.lang.isin(INDIC) & t.setting.isin(list(TUNED))
    t["holm_family"] = np.where(fam, f"7B+8B Indic x {len(TUNED)} gates", "")
    t["mcnemar_p_holm"] = np.nan
    t.loc[fam, "mcnemar_p_holm"] = holm(t.loc[fam, "mcnemar_p"])
    t["n_tests_in_family"] = np.where(fam, int(fam.sum()), 0)
    return t


def curve_max(R, n_boot=1000, seed=SEED):
    """Max over budget of the cross-fitted budget curve minus Always-RAG (fold-size-weighted mean of per-fold
    curves on X.GRID, each fold ranked by its own gate). Bootstrap within folds; the max is selected on the same
    data, so the point estimate is optimistic."""
    T = R[R.split == "test"]
    rng = np.random.default_rng(seed)
    rows = []
    for l in [x for x in LANG_ORDER if x in set(T.lang)]:
        g = T[T.lang == l]
        folds = [gf for _, gf in g.groupby("fold")]
        w = np.array([len(gf) for gf in folds], float) / len(g)
        idx = [rng.integers(0, len(gf), (n_boot, len(gf))) for gf in folds]
        for m in ["gate_lang", "twopart_lang", "max_entropy", "oracle"]:
            col = f"score__{m}"
            if col not in g:
                continue
            pt = np.zeros(len(X.GRID))
            bs = np.zeros((n_boot, len(X.GRID)))
            for wf, gf, ix in zip(w, folds, idx):
                cb, rag, s = gf.cb_in_acc.to_numpy(float), gf.rag_in_acc.to_numpy(float), gf[col].to_numpy(float)
                pt += wf * (X.curve(cb, rag, s) - rag.mean())
                bs += wf * np.array([X.curve(cb[i], rag[i], s[i]) - rag[i].mean() for i in ix])
            j = int(np.argmax(pt))
            bm = bs.max(1)
            rows.append(dict(lang=l, method=m, n=len(g), max_gain_vs_always=pt[j], at_budget=float(X.GRID[j]),
                             max_lo=float(np.quantile(bm, .025)), max_hi=float(np.quantile(bm, .975)),
                             gain_at_that_budget_lo=float(np.quantile(bs[:, j], .025)),
                             gain_at_that_budget_hi=float(np.quantile(bs[:, j], .975)),
                             share_boot_gain_at_budget_gt0=float((bs[:, j] > 0).mean())))
    return pd.DataFrame(rows)


def crc_check(R, alpha=0.2, risk="fnr"):
    """Rebuild full_lang / lang_thr:max_entropy CRC decisions at alpha from R (spot-check vs crossfit_settings)."""
    from src.conformal import crc_threshold
    rows = []
    for l in [x for x in LANG_ORDER if x in set(R.lang)]:
        for setting, m in (("full_lang", "gate_lang"), ("lang_thr:max_entropy", "max_entropy"),
                           ("twopart_lang", "twopart_lang")):
            col = f"score__{m}"
            corr, ret = [], []
            for f in sorted(R.fold.unique()):
                g = R[(R.lang == l) & (R.fold == f)]
                c, t = g[g.split == "cal"], g[g.split == "test"]
                c = c[c[col].notna()]
                tau = crc_threshold(c[col], c.helps, alpha, risk)
                r = t[col].fillna(np.inf).to_numpy(float) > tau
                corr.append(np.where(r, t.rag_in_acc, t.cb_in_acc)), ret.append(r)
            corr, ret = np.concatenate(corr).astype(float), np.concatenate(ret)
            rows.append(dict(lang=l, setting=setting, alpha=alpha, acc=corr.mean(), budget=ret.mean()))
    return pd.DataFrame(rows)


# ================================================================== B. refit-aware LAG - max entropy
def area_diff(R):
    """{lang: fold-weighted budget-curve AUC(gate_lang) - AUC(max_entropy)} on the test rows of R."""
    T = R[R.split == "test"]
    out = {}
    for l, g in T.groupby("lang"):
        v = 0.0
        for _, gf in g.groupby("fold"):
            cb, rag = gf.cb_in_acc.to_numpy(float), gf.rag_in_acc.to_numpy(float)
            v += len(gf) / len(g) * (X.curve_auc(cb, rag, gf.score__gate_lang.to_numpy(float))
                                     - X.curve_auc(cb, rag, gf.score__max_entropy.to_numpy(float)))
        out[l] = v
    return out


def boot_sample(df, hidden, rng):
    """Resample questions: parallel keys jointly across languages, native rows within their language."""
    keys = PN.qkey(df).to_numpy()
    lang = df.lang.to_numpy()
    par = df.subset.eq("parallel").to_numpy()
    pk = np.array(sorted(set(keys[par])))
    draw = pk[rng.integers(0, len(pk), len(pk))]
    cnt = pd.Series(draw).value_counts()
    wpos = df.groupby("lang").cumcount().to_numpy()
    pos = []
    for l in [x for x in LANG_ORDER if x in set(lang)]:
        lm = lang == l
        prow = np.flatnonzero(lm & par)
        pos.append(np.repeat(prow, cnt.reindex(keys[prow]).fillna(0).astype(int).to_numpy()))
        nrow = np.flatnonzero(lm & ~par)
        pos.append(nrow[rng.integers(0, len(nrow), len(nrow))])
    pos = np.concatenate(pos)
    db = df.iloc[pos].reset_index(drop=True)
    hb = {l: hidden[l][wpos[pos[db.lang.to_numpy() == l]]] for l in hidden if (db.lang == l).any()}
    return db, hb, keys[pos]


def seed_spread(df, hidden, seeds, model_seed=SEED):
    rows = []
    for s in seeds:
        d = area_diff(crossfit_rows(df, hidden, s, model_seed, lean=True))
        rows += [dict(kind="fold_seed", rep=s, fold_seed=s, lang=l, diff=v) for l, v in d.items()]
    return pd.DataFrame(rows)


def refit_boot(df, hidden, reps, seed=SEED, model_seed=SEED):
    rows = []
    for r in range(reps):
        rng = np.random.default_rng([seed, r])
        db, hb, g = boot_sample(df, hidden, rng)
        fs = int(rng.integers(0, 2**31 - 1))
        d = area_diff(crossfit_rows(db, hb, fs, model_seed, lean=True, groups=g))
        rows += [dict(kind="refit_boot", rep=r, fold_seed=fs, lang=l, diff=v) for l, v in d.items()]
        if (r + 1) % 20 == 0:
            print(f"  refit bootstrap {r + 1}/{reps}", flush=True)
    return pd.DataFrame(rows)


def _summ(v):
    v = np.asarray(v, float)
    return dict(mean=v.mean(), sd=v.std(ddof=1) if len(v) > 1 else np.nan, min=v.min(), max=v.max(),
                lo=float(np.quantile(v, .025)), hi=float(np.quantile(v, .975)), share_gt0=float((v > 0).mean()),
                p_two_sided=float(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean()))), n=len(v))


def seeds_summary(reps: pd.DataFrame, point: pd.DataFrame) -> pd.DataFrame:
    """reps: model, kind, rep, lang, diff. point: model, lang, diff (seed 13, published fold seed)."""
    rows = []
    present = [l for l in LANG_ORDER if l in set(reps.lang)]
    groups = [(m, l, [m], [l]) for m in reps.model.unique() for l in present]
    groups += [(m, "indic_mean", [m], list(INDIC)) for m in reps.model.unique()]
    mains = [m for m in MAIN if m in set(reps.model)]
    if len(mains) == 2:
        groups += [("7b+8b_mean", l, mains, [l]) for l in present]
        groups += [("7b+8b_mean", "indic_mean", mains, list(INDIC)), ("7b+8b_mean", "all_mean", mains, present)]
    for name, lname, ms, ls in groups:
        sel = reps[reps.model.isin(ms) & reps.lang.isin(ls)]
        ps = point[point.model.isin(ms) & point.lang.isin(ls)]
        r = dict(model=name, lang=lname, crossfit_seed13=ps["diff"].mean() if len(ps) == len(ms) * len(ls) else np.nan)
        for kind, pre in (("fold_seed", "seeds_"), ("refit_boot", "refit_")):
            k = sel[sel.kind == kind]
            if k.empty:
                continue
            per = k.groupby("rep")["diff"].agg(["mean", "size"])
            per = per[per["size"] == len(ms) * len(ls)]["mean"]
            if per.empty:
                continue
            r.update({pre + a: b for a, b in _summ(per).items()})
        rows.append(r)
    return pd.DataFrame(rows)


# ================================================================== C. text-fix checks
def auc_rowsets(df):
    from analysis.stats import auc
    d = labelled(df)
    rows = []
    for m in ("gate_lang", "base_llm_independent", "twopart_lang"):
        col = f"score__{m}"
        if col not in d:
            continue
        for l in [x for x in LANG_ORDER if x in set(d.lang)]:
            for rs, sp in (("test (151)", ["test"]), ("cal+test (313)", ["cal", "test"])):
                g = d[(d.lang == l) & d.split.isin(sp)]
                we = g[g.cb_wrong.astype(bool)]
                rows.append(dict(check="i_auc_rowsets", lang=l, method=m, row_set=rs, n=len(g),
                                 auc_gain=auc(g.helps.astype(float), g[col]),
                                 auc_within_error=auc(we.helps.astype(float), we[col]), n_within_error=len(we)))
    return pd.DataFrame(rows)


def tuned_distinct(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    t = pd.read_csv(path)
    t = t[t.tuning.isin(["en_tuned", "lang_tuned"])].copy()
    key = ["model", "lang", "method"]
    dup = (t.lang == "en") & (t.tuning == "lang_tuned") & t.merge(
        t[t.tuning == "en_tuned"][key + ["threshold", "acc_in"]], on=key, how="left", suffixes=("", "_en")
    ).pipe(lambda x: (x.threshold == x.threshold_en) & (x.acc_in == x.acc_in_en)).to_numpy()
    d = t[~dup].copy()
    d["mcnemar_p_holm_distinct"] = holm(d.vs_always_rag_mcnemar_p)
    d["p_boot_holm_distinct"] = holm(d.vs_always_rag_p_boot)
    out = d[key + ["tuning", "threshold", "retr_rate", "acc_in", "vs_always_rag_diff", "vs_always_rag_lo",
                   "vs_always_rag_hi", "vs_always_rag_p_boot", "vs_always_rag_mcnemar_p", "mcnemar_p_holm_distinct",
                   "p_boot_holm_distinct"]]
    return out.assign(check="ii_tuned_distinct", n_rows_tuned=len(t), n_duplicate_en=int(dup.sum()), n_distinct=len(d))


def judge_weighted(path: Path) -> pd.DataFrame:
    from analysis import judge
    a = judge.agreement(path)
    return a.assign(check="iii_judge_agreement") if not a.empty else a


# ================================================================== driver
def compute_A(model, df, hidden, test_ids, n_boot_10k=N_BOOT_10K, n_boot=1000, seed=SEED):
    R = crossfit_rows(df, hidden, SEED, seed, roles=("train", "cal", "test"))
    cf, _ = crossfit_tuned(R, n_boot_10k, seed)
    RC = R[R.split != "train"]
    tag = lambda t: t.assign(model=model)[["model", *t.columns]]  # noqa: E731
    return dict(tuned_gates=tag(cf), tuned_gates_fixed=tag(fixed_tuned(df, test_ids, n_boot_10k, seed)),
                tuned_gates_curve_max=tag(curve_max(RC, n_boot, seed)), tuned_gates_check=tag(crc_check(RC)))


def check_against(t: pd.DataFrame, tdir: Path) -> pd.DataFrame:
    """Compare rebuilt CRC decisions with the published cross-fit table (if present)."""
    p = Path(tdir) / "crossfit_settings.csv"
    if not p.exists() or t.empty:
        return t
    ref = pd.read_csv(p)
    ref = ref[ref.alpha == 0.2][["model", "lang", "setting", "acc", "budget"]]
    m = t.merge(ref, on=["model", "lang", "setting"], how="left", suffixes=("", "_crossfit_settings"))
    m["matches"] = np.where(m.acc_crossfit_settings.isna(), np.nan,
                            np.isclose(m.acc, m.acc_crossfit_settings) & np.isclose(m.budget, m.budget_crossfit_settings))
    return m


def test_ids_for(df, results: Path, model: str):
    brows = {}
    for l in set(df.lang):
        for p in sorted((results / model / l).glob("baseline_*.jsonl")):
            brows[(l, p.stem[len("baseline_"):])] = read_jsonl(p)
    return X.common_ids(df, brows) or None


def run_A_C(frames: dict, results: Path, tdir: Path, judge_csv: Path, n_boot_10k=N_BOOT_10K, n_boot=1000,
            seed=SEED, parts=("A", "C")):
    """frames: {model: (df, hidden)} scored on the fixed split (scoring.score_all [+ offline baselines])."""
    A = {}
    C = []
    for model, (df, hidden) in frames.items():
        if "A" in parts:
            print(f"[{model}] referee3 A: accuracy-tuned gates (cross-fit + fixed split)")
            for k, v in compute_A(model, df, hidden, test_ids_for(df, results, model), n_boot_10k, n_boot, seed).items():
                A.setdefault(k, []).append(v)
        if "C" in parts:
            C.append(auc_rowsets(df).assign(model=model))
    out = {k: pd.concat(v, ignore_index=True) for k, v in A.items()}
    if out:
        out["tuned_gates"] = add_holm_main(out["tuned_gates"])
        out["tuned_gates_fixed"] = add_holm_main(out["tuned_gates_fixed"])
        out["tuned_gates_check"] = check_against(out["tuned_gates_check"], tdir)
        for k, v in out.items():
            write(v, tdir, k, caption=k.replace("_", " ") + " (referee round 3, exploratory)",
                  tex_df=_tex(k, v))
    if "C" in parts:
        C += [tuned_distinct(Path(tdir) / "baseline_tuned.csv"), judge_weighted(Path(judge_csv))]
        C = pd.concat([c for c in C if not c.empty], ignore_index=True)
        C.insert(0, "check", C.pop("check"))
        write(C, tdir, "referee3_checks", caption="Referee round 3 text-fix checks")
    return out


def _tex(k, t):
    if k in ("tuned_gates", "tuned_gates_fixed"):
        g = t[t.setting.isin(list(TUNED))]
        return g.assign(diff=[f"{a:+.3f} [{b:+.3f}, {c:+.3f}]" for a, b, c in zip(g["diff"], g.lo, g.hi)])[
            ["model", "lang", "setting", "retr_rate", "acc", "always_acc", "diff", "mcnemar_p", "mcnemar_p_holm"]]
    return None


def compute_B(model, df, hidden, n_seeds=N_SEEDS, reps=N_REPS, seed=SEED) -> pd.DataFrame:
    """All replicate rows for one model: kind = seed13 (published fold seed; lean == full scoring asserted),
    fold_seed (seeds 1..n_seeds), refit_boot (reps replicates)."""
    print(f"[{model}] referee3 B: fold seed 13 (check), {n_seeds} fold seeds, {reps} refit bootstrap replicates")
    p13 = area_diff(crossfit_rows(df, hidden, SEED, seed, lean=True))
    full13 = area_diff(crossfit_rows(df, hidden, SEED, seed, lean=False))
    assert all(np.isclose(p13[l], full13[l], rtol=0, atol=1e-12) for l in p13), (p13, full13)
    r = pd.concat([pd.DataFrame([dict(kind="seed13", rep=0, fold_seed=SEED, lang=l, diff=v) for l, v in p13.items()]),
                   seed_spread(df, hidden, range(1, n_seeds + 1), seed), refit_boot(df, hidden, reps, seed, seed)],
                  ignore_index=True)
    return r.assign(model=model)[["model", "kind", "rep", "fold_seed", "lang", "diff"]]


def summarise_B(cache: Path, tdir: Path, models=None) -> pd.DataFrame:
    """Reads {cache}/referee3_B__{model}.csv for every model present (or the given ones) and writes
    tables/lag_vs_maxent_seeds.csv + lag_vs_maxent_seeds_reps.csv."""
    fs = sorted(Path(cache).glob("referee3_B__*.csv"))
    reps_t = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    if models:
        reps_t = reps_t[reps_t.model.isin(models)]
    order = {m: i for i, m in enumerate(list(MAIN) + sorted(set(reps_t.model) - set(MAIN)))}
    reps_t = reps_t.sort_values(["model", "kind", "rep", "lang"], key=lambda c: c.map(order) if c.name == "model" else c)
    point = reps_t[reps_t.kind == "seed13"][["model", "lang", "diff"]]
    summ = seeds_summary(reps_t[reps_t.kind != "seed13"], point)
    ref = Path(tdir) / "crossfit_budget_auc.csv"
    if ref.exists():
        c = pd.read_csv(ref)
        c = c[c.method == "gate_lang - max_entropy"][["model", "lang", "auc", "lo", "hi"]].rename(
            columns={"auc": "published_crossfit", "lo": "published_lo_foldfixed", "hi": "published_hi_foldfixed"})
        summ = summ.merge(c, on=["model", "lang"], how="left")
        summ["check_seed13"] = np.where(summ.published_crossfit.isna(), np.nan,
                                        np.isclose(summ.crossfit_seed13, summ.published_crossfit, rtol=0, atol=1e-12))
    write(summ, tdir, "lag_vs_maxent_seeds", caption="LAG - max entropy budget-curve area: fold seeds and refit bootstrap",
          tex_df=summ[[c for c in ["model", "lang", "crossfit_seed13", "seeds_mean", "seeds_min", "seeds_max",
                                   "seeds_share_gt0", "refit_lo", "refit_hi", "refit_share_gt0"] if c in summ]])
    reps_t.to_csv(Path(tdir) / "lag_vs_maxent_seeds_reps.csv", index=False)
    return summ


def run_B(frames: dict, tdir: Path, cache: Path, n_seeds=N_SEEDS, reps=N_REPS, seed=SEED):
    Path(cache).mkdir(parents=True, exist_ok=True)
    for model, (df, hidden) in frames.items():
        compute_B(model, df, hidden, n_seeds, reps, seed).to_csv(Path(cache) / f"referee3_B__{model}.csv", index=False)
    return summarise_B(cache, tdir, list(frames))


def main(argv=None):
    from analysis.frames import add_common_args
    from analysis.load import discover
    ap = add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--parts", nargs="+", default=["A", "B", "C"], help="A, B, C; or Bsum alone (summarise cached B)")
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--refit-reps", type=int, default=N_REPS)
    ap.add_argument("--n-boot-10k", type=int, default=N_BOOT_10K)
    ap.add_argument("--judge-csv", default="analysis/judge_check.csv")
    ap.add_argument("--b-no-summary", action="store_true",
                    help="part B: only write {out}/cache/referee3_B__{model}.csv (parallel runs; then --parts Bsum)")
    args = ap.parse_args(argv)
    np.seterr(all="ignore")
    from analysis import offline_baselines as OB
    models = args.models or [m for m in discover(Path(args.results))]
    tdir, cache = Path(args.out) / "tables", Path(args.out) / "cache"
    if args.parts == ["Bsum"]:
        summarise_B(cache, tdir, args.models)
        return
    loaded = PN.load_frames(args, models)
    frames = {}
    for m, (df, hidden, info, _) in loaded.items():
        df, _ = OB.add_scores(df, Path(args.hits_dir), False, Path(args.out) / "cache", args.seed)  # LLM-independent
        frames[m] = (df, hidden)
    run_A_C(frames, Path(args.results), tdir, Path(args.judge_csv), args.n_boot_10k, args.n_boot, args.seed,
            [p for p in args.parts if p in ("A", "C")])
    if "B" in args.parts:
        if args.b_no_summary:
            for m, (df, hidden) in frames.items():
                compute_B(m, df, hidden, args.seeds, args.refit_reps, args.seed).to_csv(
                    cache / f"referee3_B__{m}.csv", index=False)
        else:
            run_B(frames, tdir, cache, args.seeds, args.refit_reps, args.seed)
    print("done")


if __name__ == "__main__":
    main()
