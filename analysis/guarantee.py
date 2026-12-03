"""Empirical check of the per-language risk guarantee by repeated calibration/test re-splits (REVIEW.md item 7).

    python -m analysis.guarantee --results results --out analysis [--models ...] [--reps 1000]

Gates and the probe stay as trained on the fixed train split. For each model, each re-split draws, independently per
language, a uniformly random partition of that language's cal+test rows into a calibration part and a test part of
the original sizes (not stratified by label: plain exchangeable re-splits, the CRC assumption). Thresholds are
re-calibrated on the calibration part exactly as in tables/settings.csv (conformal risk control on the missed-gain
rate), then missed-gain rate, budget and In-Accuracy are measured on the test part.

Writes {out}/tables/guarantee_resplit.csv (one row per model x language x alpha x setting) and
{out}/tables/guarantee_counts.csv (cells with realized miss <= alpha: single original split, from settings.csv,
for every setting there; and over re-splits, for the re-split settings).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.experiments import ALPHAS, labelled
from analysis.load import LANG_ORDER
from analysis.tables import write
from src.conformal import crc_threshold

# (setting name as in tables/settings.csv, score, where the threshold is calibrated)
SETTINGS = [("full_lang", "gate_lang", "lang"), ("en_gate+lang_thr", "gate_en", "lang"),
            ("pooled+mondrian", "gate_pooled", "lang"), ("pooled+global", "gate_pooled", "global"),
            ("en_only", "gate_en", "en"), ("lang_thr:max_entropy", "max_entropy", "lang"),
            ("en_thr:max_entropy", "max_entropy", "en")]
REPS = 1000
EPS = 1e-9


def _arrays(df: pd.DataFrame, scores: list[str]) -> dict:
    d = labelled(df)
    d = d[d.split.isin(["cal", "test"])]
    out = {}
    for l in dict.fromkeys(d["lang"]):
        g = d[d.lang == l]
        out[l] = dict(s={s: g[f"score__{s}"].to_numpy(float) for s in scores}, helps=g["helps"].to_numpy(bool),
                      cb=g["cb_in_acc"].to_numpy(float), rag=g["rag_in_acc"].to_numpy(float),
                      is_cal=(g["split"] == "cal").to_numpy(), n_cal=int((g["split"] == "cal").sum()))
    return out


def _tau(s, h, alpha, risk):
    ok = ~np.isnan(s)
    return crc_threshold(s[ok], h[ok], alpha, risk)


def _evaluate(A: dict, cal_idx: dict, alphas, settings, risk) -> dict:
    """{(setting, lang, alpha): (fnr, budget, acc, n_test_helps)} for one partition of every language."""
    langs = list(A)
    scores = {s for _, s, _ in settings}
    res = {}
    for a in alphas:
        tau = {(l, s): _tau(A[l]["s"][s][cal_idx[l]], A[l]["helps"][cal_idx[l]], a, risk) for l in langs for s in scores}
        glob = {s: _tau(np.concatenate([A[l]["s"][s][cal_idx[l]] for l in langs]),
                        np.concatenate([A[l]["helps"][cal_idx[l]] for l in langs]), a, risk) for s in scores}
        for l in langs:
            te = ~cal_idx[l]
            h, cb, rag = A[l]["helps"][te], A[l]["cb"][te], A[l]["rag"][te]
            for name, s, where in settings:
                if where == "en" and "en" not in A:
                    continue
                t = tau[(l, s)] if where == "lang" else glob[s] if where == "global" else tau[("en", s)]
                sc = A[l]["s"][s][te]
                if np.isnan(sc).all():
                    continue
                r = np.where(np.isnan(sc), np.inf, sc) > t  # NaN score -> retrieve, as in settings_table
                fnr = float((~r[h]).mean()) if h.any() else np.nan
                res[(name, l, a)] = (fnr, float(r.mean()), float(np.where(r, rag, cb).mean()), int(h.sum()))
    return res


def resplit_table(df: pd.DataFrame, alphas=ALPHAS, reps: int = REPS, seed: int = 13, risk: str = "fnr",
                  settings=SETTINGS) -> pd.DataFrame:
    settings = [x for x in settings if f"score__{x[1]}" in df]
    if not settings or "helps" not in df:
        return pd.DataFrame()
    A = _arrays(df, sorted({s for _, s, _ in settings}))
    orig = _evaluate(A, {l: A[l]["is_cal"] for l in A}, alphas, settings, risk)
    rng = np.random.default_rng(seed)
    acc = {}
    for _ in range(reps):
        cal_idx = {}
        for l in A:
            m = np.zeros(len(A[l]["helps"]), bool)
            m[rng.permutation(len(m))[:A[l]["n_cal"]]] = True
            cal_idx[l] = m
        for k, v in _evaluate(A, cal_idx, alphas, settings, risk).items():
            acc.setdefault(k, []).append(v)
    score_of = {n: s for n, s, _ in settings}
    where_of = {n: w for n, _, w in settings}
    rows = []
    for (name, l, a), v in acc.items():
        v = np.array(v, float)
        f = v[:, 0]
        fv = f[~np.isnan(f)]
        o = orig.get((name, l, a), (np.nan,) * 4)
        rows.append(dict(lang=l, alpha=a, setting=name, score=score_of[name], threshold=where_of[name],
                         n_resplits=len(v), n_cal=A[l]["n_cal"], n_test=len(A[l]["helps"]) - A[l]["n_cal"],
                         n_helps_pool=int(A[l]["helps"].sum()), mean_test_helps=float(v[:, 3].mean()),
                         n_resplits_no_test_helps=int(np.isnan(f).sum()),
                         fnr_mean=float(fv.mean()) if len(fv) else np.nan, fnr_sd=float(fv.std()) if len(fv) else np.nan,
                         fnr_q05=float(np.quantile(fv, .05)) if len(fv) else np.nan,
                         fnr_q95=float(np.quantile(fv, .95)) if len(fv) else np.nan,
                         mean_fnr_within_alpha=bool(len(fv) and fv.mean() <= a + EPS),
                         frac_fnr_le_alpha=float((fv <= a + EPS).mean()) if len(fv) else np.nan,
                         budget_mean=float(v[:, 1].mean()), budget_sd=float(v[:, 1].std()),
                         acc_mean=float(v[:, 2].mean()), acc_sd=float(v[:, 2].std()),
                         orig_split_fnr=o[0], orig_split_budget=o[1], orig_split_acc=o[2]))
    order = {n: i for i, (n, _, _) in enumerate(settings)}
    t = pd.DataFrame(rows)
    lo = {l: i for i, l in enumerate(LANG_ORDER)}
    return t.assign(_o=t.setting.map(order), _l=t.lang.map(lo)).sort_values(["alpha", "_o", "_l"], kind="stable") \
        .drop(columns=["_o", "_l"]).reset_index(drop=True)


def with_model(t: pd.DataFrame, model: str) -> pd.DataFrame:
    return t if t.empty else t.assign(model=model)[["model", *t.columns]]


GROUPS = {"7B+8B": ["qwen2.5-7b", "llama3.1-8b"]}


def counts_table(settings: pd.DataFrame, resplit: pd.DataFrame | None = None) -> pd.DataFrame:
    """Cells (language x alpha) with realized missed-gain rate <= alpha. single_split_*: the one original cal/test
    split of tables/settings.csv (every setting there). resplit_*: mean over re-splits <= alpha, and the
    average share of re-splits with realized <= alpha (re-split settings only)."""
    s = settings[settings.fnr.notna()].copy()
    groups = {**{m: [m] for m in dict.fromkeys(s.model)},
              **{g: ms for g, ms in GROUPS.items() if set(ms) <= set(s.model)}}
    rows = []
    for gname, ms in groups.items():
        g = s[s.model.isin(ms)]
        for st, h in g.groupby("setting", sort=False):
            r = dict(models=gname, setting=st, n_cells=len(h),
                     single_split_within=int((h.fnr <= h.alpha + EPS).sum()),
                     single_split_within_indic=int(((h.fnr <= h.alpha + EPS) & (h.lang != "en")).sum()),
                     n_cells_indic=int((h.lang != "en").sum()),
                     single_split_mean_budget=float(h.budget.mean()), single_split_mean_acc=float(h.acc_in.mean()))
            if resplit is not None and not resplit.empty:
                rr = resplit[resplit.model.isin(ms) & (resplit.setting == st)]
                if len(rr):
                    r.update(resplit_n_cells=len(rr), resplit_mean_within=int(rr.mean_fnr_within_alpha.sum()),
                             resplit_avg_frac_within=float(rr.frac_fnr_le_alpha.mean()),
                             resplit_max_mean_fnr_minus_alpha=float((rr.fnr_mean - rr.alpha).max()),
                             resplit_mean_budget=float(rr.budget_mean.mean()), resplit_mean_acc=float(rr.acc_mean.mean()))
            rows.append(r)
    return pd.DataFrame(rows)


def tex_view(t: pd.DataFrame) -> pd.DataFrame:
    if t.empty:
        return t
    return pd.DataFrame(dict(model=t.model, setting=t.setting, lang=t.lang, alpha=t.alpha,
                             miss_mean_sd=[f"{a:.3f} ({b:.3f})" for a, b in zip(t.fnr_mean, t.fnr_sd)],
                             share_le_alpha=t.frac_fnr_le_alpha, budget=t.budget_mean, acc=t.acc_mean))


def write_tables(resplit: pd.DataFrame, settings: pd.DataFrame | None, tdir: Path):
    if not resplit.empty:
        write(resplit, tdir, "guarantee_resplit", caption=f"Missed-gain rate over {int(resplit.n_resplits.max())} "
              "random calibration/test re-splits (gates fixed)", tex_df=tex_view(resplit))
    if settings is not None and not settings.empty:
        write(counts_table(settings, resplit), tdir, "guarantee_counts",
              caption="Cells with realized missed-gain rate at or below alpha")


def main(argv=None):
    from analysis.frames import add_common_args, frames_from_args
    ap = add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--risk", default="fnr")
    ap.add_argument("--alphas", type=float, nargs="+", default=list(ALPHAS))
    args = ap.parse_args(argv)
    np.seterr(all="ignore")
    ts = [with_model(resplit_table(df, args.alphas, args.reps, args.seed, args.risk), m)
          for m, df, _ in frames_from_args(args)]
    t = pd.concat([x for x in ts if not x.empty], ignore_index=True)
    sp = Path(args.out) / "tables" / "settings.csv"
    write_tables(t, pd.read_csv(sp) if sp.exists() else None, Path(args.out) / "tables")
    print(t[t.alpha == 0.2].round(3).to_string())


if __name__ == "__main__":
    main()
