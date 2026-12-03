"""RQ1 robustness to question source (REVIEW.md item 4).

    python -m analysis.rq1_confound --results results --out analysis [--models ...]

tables/rq1_diff.csv: AUC(Indic) - AUC(English) for the untrained uncertainty signals, targets helps and closed-book
wrong, on three row sets:
  all, native: rows of each language resampled independently (1,000 bootstrap draws per language; the two
               languages' questions are different items, so there is nothing to pair);
  parallel:    the same parallel items in both languages (gold_flag ok in both), resampled jointly by item
               (paired bootstrap).
95% percentile CI; two-sided bootstrap p = 2 min(P(d<=0), P(d>=0)).
tables/rq1_by_subset.csv: ROC-AUC with bootstrap CI per language x subset (all/native/parallel) for every signal and
gate (gates on calibration+test rows only, as in tables/rq1_auc.csv).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from analysis.experiments import _trained, labelled
from analysis.load import LANG_ORDER
from analysis.stats import N_BOOT, SEED
from analysis.tables import write

DIFF_SIGNALS = ("max_entropy", "mean_entropy", "perplexity", "probe_en")
SUBSET_METHODS = ("max_entropy", "mean_entropy", "perplexity", "probe_en", "xling_disagree", "gate_en", "gate_lang",
                  "gate_pooled")
TARGETS = ("helps", "cb_wrong")


def fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    """ROC-AUC via average ranks (identical to sklearn's roc_auc_score, ties counted 1/2)."""
    y = np.asarray(y, bool)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _boot_auc(y, s, idx):
    return np.array([fast_auc(y[i], s[i]) for i in idx])


def item_key(qid: str, lang: str) -> str:
    """Language-independent item key: 'hi-par-0007' -> 'par-0007'."""
    return "-".join(p for p in str(qid).split("-") if p != lang)


def _p(bs):
    bs = bs[~np.isnan(bs)]
    return float(min(1, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))) if len(bs) else np.nan


def _ci(bs):
    bs = bs[~np.isnan(bs)]
    return (float(np.quantile(bs, .025)), float(np.quantile(bs, .975))) if len(bs) else (np.nan, np.nan)


def _subset(g, name):
    return g if name == "all" else g[g.subset == name]


def diff_table(df: pd.DataFrame, n_boot=N_BOOT, seed=SEED, signals=DIFF_SIGNALS) -> pd.DataFrame:
    d = labelled(df)
    if "en" not in set(d.lang):
        return pd.DataFrame()
    d = d.assign(item=[item_key(i, l) for i, l in zip(d.id, d.lang)])
    rows = []
    langs = [l for l in LANG_ORDER if l in set(d.lang) and l != "en"]
    for sig in [s for s in signals if f"score__{s}" in d]:
        for target in TARGETS:
            for sub in ("all", "native", "parallel"):
                en = _subset(d[(d.lang == "en") & d[f"score__{sig}"].notna()], sub)
                for l in langs:
                    rng = np.random.default_rng(seed)
                    g = _subset(d[(d.lang == l) & d[f"score__{sig}"].notna()], sub)
                    if sub == "parallel":
                        common = sorted(set(g.item) & set(en.item))
                        g = g.set_index("item").loc[common]
                        e = en.set_index("item").loc[common]
                        how = "paired by parallel item"
                    else:
                        e, how = en, "independent per language"
                    yl, sl = g[target].to_numpy(float), g[f"score__{sig}"].to_numpy(float)
                    ye, se = e[target].to_numpy(float), e[f"score__{sig}"].to_numpy(float)
                    if len(yl) < 2 or len(ye) < 2:
                        continue
                    il = rng.integers(0, len(yl), (n_boot, len(yl)))
                    ie = il if sub == "parallel" else rng.integers(0, len(ye), (n_boot, len(ye)))
                    al, ae = fast_auc(yl, sl), fast_auc(ye, se)
                    bs = _boot_auc(yl, sl, il) - _boot_auc(ye, se, ie)
                    lo, hi = _ci(bs)
                    rows.append(dict(subset=sub, signal=sig, target=target, lang=l, bootstrap=how,
                                     n_lang=len(yl), n_pos_lang=int(np.nansum(yl)), n_en=len(ye),
                                     n_pos_en=int(np.nansum(ye)), auc_lang=al, auc_en=ae, diff=al - ae, lo=lo, hi=hi,
                                     p_boot=_p(bs)))
    return pd.DataFrame(rows)


def by_subset_table(df: pd.DataFrame, n_boot=N_BOOT, seed=SEED, methods=SUBSET_METHODS) -> pd.DataFrame:
    d = labelled(df)
    rows = []
    for m in [m for m in methods if f"score__{m}" in d]:
        ev = d[d.split != "train"] if _trained(m) else d
        for l in [l for l in LANG_ORDER if l in set(ev.lang)]:
            for sub in ("all", "native", "parallel"):
                g = _subset(ev[(ev.lang == l) & ev[f"score__{m}"].notna()], sub)
                if len(g) < 2:
                    continue
                for target in TARGETS:
                    y, s = g[target].to_numpy(float), g[f"score__{m}"].to_numpy(float)
                    bs = _boot_auc(y, s, np.random.default_rng(seed).integers(0, len(y), (n_boot, len(y))))
                    lo, hi = _ci(bs)
                    rows.append(dict(lang=l, subset=sub, method=m, target=target,
                                     rows="cal+test" if _trained(m) else "all labelled", n=len(g),
                                     n_pos=int(np.nansum(y)), pos_rate=float(np.nanmean(y)), auc=fast_auc(y, s),
                                     lo=lo, hi=hi))
    return pd.DataFrame(rows)


def diff_tex(t: pd.DataFrame) -> pd.DataFrame:
    if t.empty:
        return t
    t = t[t.target == "helps"]
    return pd.DataFrame(dict(model=t.model, subset=t.subset, signal=t.signal, lang=t.lang,
                             auc=[f"{a:.2f} vs {b:.2f}" for a, b in zip(t.auc_lang, t.auc_en)],
                             diff=[f"{a:+.3f} [{b:+.3f}, {c:+.3f}]" for a, b, c in zip(t["diff"], t.lo, t.hi)],
                             p=t.p_boot))


def subset_tex(t: pd.DataFrame) -> pd.DataFrame:
    if t.empty:
        return t
    t = t[(t.target == "helps") & (t.subset != "all")]
    t = t.assign(v=[f"{a:.2f} [{b:.2f}, {c:.2f}] ({k})" for a, b, c, k in zip(t.auc, t.lo, t.hi, t.n_pos)])
    p = t.pivot_table(index=["model", "subset", "method"], columns="lang", values="v", aggfunc="first", sort=False)
    return p.reindex(columns=[l for l in LANG_ORDER if l in p.columns]).reset_index()


def write_tables(diff: pd.DataFrame, sub: pd.DataFrame, tdir: Path):
    if not diff.empty:
        write(diff, tdir, "rq1_diff", caption="AUC(Indic) minus AUC(English), bootstrap 95% CI", tex_df=diff_tex(diff))
    if not sub.empty:
        write(sub, tdir, "rq1_by_subset", caption="ROC-AUC by question subset (n positives in parentheses)",
              tex_df=subset_tex(sub))


def main(argv=None):
    from analysis.frames import add_common_args, frames_from_args
    from analysis.guarantee import with_model
    args = add_common_args(argparse.ArgumentParser(description=__doc__)).parse_args(argv)
    np.seterr(all="ignore")
    ds, ss = [], []
    for m, df, _ in frames_from_args(args):
        ds.append(with_model(diff_table(df, args.n_boot, args.seed), m))
        ss.append(with_model(by_subset_table(df, args.n_boot, args.seed), m))
    cat = lambda ts: pd.concat([t for t in ts if not t.empty], ignore_index=True)  # noqa: E731
    d, s = cat(ds), cat(ss)
    write_tables(d, s, Path(args.out) / "tables")
    print(d[(d.target == "helps")].round(3).to_string())


if __name__ == "__main__":
    main()
