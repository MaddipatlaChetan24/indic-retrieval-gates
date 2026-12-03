"""Mondrian groups from an OBSERVABLE proxy for question source (REFEREE_REPORT.md round 2, New 2). CPU only, no LLM.

    python -m analysis.guarantee_proxy --results results --out analysis [--models ...] [--resplits 1000]

The native/parallel source label is not known at query time. Here the conformal threshold is calibrated per
language x proxy bin instead, where the proxy is computed from the question alone before any generation:
  bm25_top1        BM25 score of the top passage (the gate already runs this search: bm25 feature family)
  entity_coverage  share of question tokens found in the top-5 BM25 passages (question-side feature)
  random3          control: three uninformative groups of tercile size (crc32 of the question id mod 3)
Bin edges are the per-language terciles of the proxy on TRAIN rows only (np.unique of the 1/3, 2/3 quantiles, so
ties may give fewer bins); rows with a missing proxy form their own bin. Calibration groups with no helps rows get
tau = -inf (always retrieve), as crc_threshold does for any empty group.

Two tests, both for full_lang LAG (score gate_lang) and maximum entropy (score max_entropy), alpha in ALPHAS:
  shift    calibrate on native rows, test on parallel rows (and the reverse), row sets as guarantee_shift_matched.csv
           (cal->test, nontrain). Calibration 'lang' (language only) and 'lang_x_proxy:<p>'; plus
           'lang@budget_of:lang_x_proxy:<p>': the same score cut once per language at the proxy rule's budget (top-k),
           i.e. what the proxy buys beyond retrieving more.
  resplit  1,000 exchangeable re-splits of each language's cal+test rows (same draws as referee.mondrian_source:
           same seed, same order), calibration 'lang', 'lang_x_source' (oracle, not observable) and
           'lang_x_proxy:<p>'; test rows evaluated per source (native, parallel).

Writes {out}/tables/guarantee_proxy.csv (cells) and guarantee_proxy_summary.csv/.tex (cells within alpha, mean miss,
budget, In-Accuracy, hurts retrieved; 7B+8B; all languages and Indic only).
"""
from __future__ import annotations

import argparse
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import guarantee as G
from analysis.experiments import ALPHAS, _matched_topk, labelled
from analysis.load import LANG_ORDER
from analysis.review2 import ROWSETS, _rows
from analysis.tables import write
from src.conformal import crc_threshold

SEED = 13
EPS = 1e-9
PROXIES = ("bm25_top1", "entity_coverage", "random3")  # random3: control, see with_bins
SCORES = (("full_lang", "gate_lang"), ("lang_thr:max_entropy", "max_entropy"))
MAIN_MODELS = ("qwen2.5-7b", "llama3.1-8b")


def _langs(d):
    return [l for l in LANG_ORDER if l in set(d.lang)]


def proxy_bins(df: pd.DataFrame, col: str, k: int = 3) -> pd.Series:
    """Per-language quantile bin of df[col] with edges fit on train rows only. NaN proxy -> bin -1."""
    out = pd.Series(-1, index=df.index, dtype=int)
    if col not in df:
        return out
    for l in dict.fromkeys(df.lang):
        m = (df.lang == l).to_numpy()
        tr = df.loc[m & (df.split == "train").to_numpy(), col].dropna().to_numpy(float)
        x = df.loc[m, col].to_numpy(float)
        if not len(tr):
            continue
        edges = np.unique(np.quantile(tr, np.arange(1, k) / k))
        b = np.searchsorted(edges, x, side="right")
        out[m] = np.where(np.isnan(x), -1, b)
    return out


def _metrics(r, h, hurts, cb, rag):
    return (float((~r[h]).mean()) if h.any() else np.nan, float(r.mean()), float(np.where(r, rag, cb).mean()),
            float((r & hurts).mean()), float(rag.mean()), int(h.sum()))


def _taus(s, h, grp, cal, a, risk):
    return {g: crc_threshold(s[cal & (grp == g)], h[cal & (grp == g)], a, risk) for g in np.unique(grp[cal])}


def _apply(s, grp, taus):
    t = np.array([taus.get(g, -np.inf) for g in grp], float)
    return np.where(np.isnan(s), np.inf, s) > t


def _arrays(g: pd.DataFrame, proxies) -> dict:
    return dict(h=g.helps.to_numpy(bool), hurts=(g.label == "hurts").to_numpy(), cb=g.cb_in_acc.to_numpy(float),
                rag=g.rag_in_acc.to_numpy(float), src=g.subset.to_numpy(),
                grp={"lang": np.zeros(len(g), int), "lang_x_source": (g.subset == "parallel").to_numpy(int),
                     **{f"lang_x_proxy:{p}": g[f"_bin_{p}"].to_numpy(int) for p in proxies}},
                s={sc: g[f"score__{sc}"].to_numpy(float) for _, sc in SCORES if f"score__{sc}" in g})


def with_bins(df: pd.DataFrame, proxies=PROXIES) -> pd.DataFrame:
    """random3 is a CONTROL, not a proxy: crc32(id) mod 3, i.e. three groups of the same size as the tercile bins that
    carry no information. It separates what the proxy groups buy through information from what they buy only through
    smaller calibration groups (larger 1/(n+1) term, lower threshold, higher budget)."""
    d = labelled(df).copy()
    if "random3" in proxies:
        d["random3"] = [float(zlib.crc32(str(i).encode()) % 3) for i in d["id"]]
    for p in proxies:
        d[f"_bin_{p}"] = proxy_bins(d, p)
    return d


def shift_proxy(df: pd.DataFrame, alphas=ALPHAS, risk: str = "fnr", proxies=PROXIES) -> pd.DataFrame:
    d = with_bins(df, proxies)
    rows = []
    for rs, (cp, tp) in ROWSETS.items():
        for src, dst in (("native", "parallel"), ("parallel", "native")):
            for l in _langs(d):
                c = _rows(d[(d.subset == src) & (d.lang == l)], cp)
                t = _rows(d[(d.subset == dst) & (d.lang == l)], tp)
                if c.empty or t.empty:
                    continue
                C, T = _arrays(c, proxies), _arrays(t, proxies)
                for name, sc in SCORES:
                    if sc not in C["s"]:
                        continue
                    cs = C["s"][sc]
                    ok = ~np.isnan(cs)
                    for a in alphas:
                        for cal in ["lang", *[f"lang_x_proxy:{p}" for p in proxies]]:
                            taus = _taus(cs, C["h"], C["grp"][cal], ok, a, risk)
                            r = _apply(T["s"][sc], T["grp"][cal], taus)
                            v = _metrics(r, T["h"], T["hurts"], T["cb"], T["rag"])
                            n_fb = sum(1 for g in np.unique(T["grp"][cal]) if not np.isfinite(taus.get(g, -np.inf)))
                            if cal != "lang":  # same score, one per-language cut retrieving as many rows
                                rm = _matched_topk(T["s"][sc], int(r.sum()))
                                vm = _metrics(rm, T["h"], T["hurts"], T["cb"], T["rag"])
                                rows.append(dict(test="shift", rows=rs, direction=f"{src}->{dst}", lang=l, alpha=a,
                                                 setting=name, score=sc, calibration=f"lang@budget_of:{cal}",
                                                 test_source=dst, n_resplits=1, n_test=len(t), mean_test_pos=vm[5],
                                                 miss=vm[0], within_alpha=bool(vm[5] and vm[0] <= a + EPS),
                                                 budget=vm[1], acc_in=vm[2], hurts_retrieved=vm[3],
                                                 acc_loss_vs_always=vm[4] - vm[2]))
                            rows.append(dict(test="shift", rows=rs, direction=f"{src}->{dst}", lang=l, alpha=a,
                                             setting=name, score=sc, calibration=cal, test_source=dst, n_resplits=1,
                                             n_test=len(t), mean_test_pos=v[5], miss=v[0], miss_sd=np.nan,
                                             frac_miss_le_alpha=float(v[0] <= a + EPS) if v[5] else np.nan,
                                             within_alpha=bool(v[5] and v[0] <= a + EPS), budget=v[1], acc_in=v[2],
                                             hurts_retrieved=v[3], acc_loss_vs_always=v[4] - v[2],
                                             n_test_bins_always_retrieve=n_fb,
                                             n_cal_groups=len(taus), min_cal_pos_per_group=int(min(
                                                 (C["h"][ok & (C["grp"][cal] == g)].sum() for g in taus), default=0))))
    return pd.DataFrame(rows)


def resplit_proxy(df: pd.DataFrame, alphas=ALPHAS, reps: int = G.REPS, seed: int = SEED, risk: str = "fnr",
                  proxies=PROXIES) -> pd.DataFrame:
    """Same partitions as referee.mondrian_source (rng = default_rng(seed); per rep, per language in LANG_ORDER, one
    permutation of that language's cal+test rows; first n_cal rows calibrate)."""
    d = with_bins(df, proxies)
    d = d[d.split.isin(["cal", "test"])]
    langs = _langs(d)
    Gl = {l: d[d.lang == l].reset_index(drop=True) for l in langs}
    A = {l: _arrays(Gl[l], proxies) for l in langs}
    n_cal = {l: int((Gl[l].split == "cal").sum()) for l in langs}
    cals = ["lang", "lang_x_source", *[f"lang_x_proxy:{p}" for p in proxies]]
    acc = {}

    def one(cm_by_lang, tag):
        for l in langs:
            X = A[l]
            for name, sc in SCORES:
                if sc not in X["s"]:
                    continue
                s = X["s"][sc]
                cm = cm_by_lang[l] & ~np.isnan(s)
                for a in alphas:
                    for cal in cals:
                        r = _apply(s, X["grp"][cal], _taus(s, X["h"], X["grp"][cal], cm, a, risk))
                        for so in ("native", "parallel"):
                            te = ~cm_by_lang[l] & (X["src"] == so)
                            v = _metrics(r[te], X["h"][te], X["hurts"][te], X["cb"][te], X["rag"][te])
                            acc.setdefault((tag, l, name, sc, a, cal, so), []).append(v)

    one({l: (Gl[l].split == "cal").to_numpy() for l in langs}, "original split")
    rng = np.random.default_rng(seed)
    for _ in range(reps):
        cm = {}
        for l in langs:
            m = np.zeros(len(Gl[l]), bool)
            m[rng.permutation(len(m))[:n_cal[l]]] = True
            cm[l] = m
        one(cm, "resplits")
    rows = []
    for (tag, l, name, sc, a, cal, so), v in acc.items():
        v = np.array(v, float)
        f = v[:, 0][~np.isnan(v[:, 0])]
        rows.append(dict(test="resplit", rows=tag, direction="exchangeable", lang=l, alpha=a, setting=name, score=sc,
                         calibration=cal, test_source=so, n_resplits=len(v), mean_test_pos=float(v[:, 5].mean()),
                         miss=float(f.mean()) if len(f) else np.nan, miss_sd=float(f.std()) if len(f) else np.nan,
                         frac_miss_le_alpha=float((f <= a + EPS).mean()) if len(f) else np.nan,
                         within_alpha=bool(len(f) and f.mean() <= a + EPS), budget=float(v[:, 1].mean()),
                         acc_in=float(v[:, 2].mean()), hurts_retrieved=float(v[:, 3].mean()),
                         acc_loss_vs_always=float((v[:, 4] - v[:, 2]).mean())))
    return pd.DataFrame(rows)


def proxy_diagnostic(df: pd.DataFrame, proxies=PROXIES) -> pd.DataFrame:
    """How well each proxy bin separates source: parallel share and helps rate per language x bin (non-train rows)."""
    d = with_bins(df, proxies)
    d = d[d.split != "train"]
    rows = []
    for p in proxies:
        for (l, b), g in d.groupby(["lang", f"_bin_{p}"]):
            rows.append(dict(test="proxy_bins", calibration=f"lang_x_proxy:{p}", lang=l, bin=int(b), n=len(g),
                             parallel_share=float((g.subset == "parallel").mean()), helps_rate=float(g.helps.mean())))
    return pd.DataFrame(rows)


def summary(t: pd.DataFrame, models=MAIN_MODELS) -> pd.DataFrame:
    t = t[t.model.isin(models) & t.test.isin(["shift", "resplit"])]
    t = t[(t.rows != "original split") & ((t.test == "resplit") | (t.direction == "native->parallel"))]
    rows = []
    keys = ["test", "rows", "setting", "calibration", "test_source"]
    for scope in ("all", "indic"):
        s = t if scope == "all" else t[t.lang != "en"]
        for k, g in s.groupby(keys, sort=False):
            g = g[g.mean_test_pos > 0]
            rows.append(dict(zip(keys, k), langs=scope, n_cells=len(g), cells_within_alpha=int(g.within_alpha.sum()),
                             mean_miss=g.miss.mean(), mean_miss_minus_alpha=(g.miss - g.alpha).mean(),
                             max_miss_minus_alpha=(g.miss - g.alpha).max(), budget=g.budget.mean(),
                             acc_in=g.acc_in.mean(), acc_loss_vs_always=g.acc_loss_vs_always.mean(),
                             hurts_retrieved=g.hurts_retrieved.mean()))
    return pd.DataFrame(rows)


def tex_view(s: pd.DataFrame) -> pd.DataFrame:
    s = s[(s.langs == "indic") & (s.test_source == "parallel") & (s.rows.isin(["cal->test", "resplits"]))]
    return pd.DataFrame(dict(test=s.test, gate=s.setting.str.replace("lang_thr:", ""), groups=s.calibration,
                             within=[f"{a}/{b}" for a, b in zip(s.cells_within_alpha, s.n_cells)], miss=s.mean_miss,
                             budget=s.budget, acc=s.acc_in, hurts=s.hurts_retrieved))


def compute(model: str, df: pd.DataFrame, alphas=ALPHAS, reps: int = G.REPS, seed: int = SEED, risk: str = "fnr"):
    if "label" not in df or df["label"].isna().all():
        return pd.DataFrame()
    t = pd.concat([shift_proxy(df, alphas, risk), resplit_proxy(df, alphas, reps, seed, risk), proxy_diagnostic(df)],
                  ignore_index=True)
    return t.assign(model=model)[["model", *t.columns]]


def write_tables(parts: list[pd.DataFrame], tdir: Path):
    parts = [p for p in parts if not p.empty]
    if not parts:
        return
    t = pd.concat(parts, ignore_index=True)
    s = summary(t)
    write(t, tdir, "guarantee_proxy", tex_df=tex_view(s) if not s.empty else None, caption="Mondrian conformal thresholds by language x observable proxy bin "
          "(BM25 top-1 score or entity-coverage tercile, edges from train rows): shift and re-split tests; 7B+8B, "
          "Indic languages, parallel test rows")
    if not s.empty:
        write(s, tdir, "guarantee_proxy_summary", tex_df=tex_view(s),
              caption="Observable-proxy Mondrian groups vs language-only and language x source (oracle) groups; "
                      "7B+8B, Indic languages, parallel test rows, alpha in {.1,.2,.3}")


def main(argv=None):
    from analysis.frames import add_common_args, frames_from_args
    ap = add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--resplits", type=int, default=G.REPS)
    ap.add_argument("--risk", default="fnr")
    args = ap.parse_args(argv)
    np.seterr(all="ignore")
    parts = [compute(m, df, ALPHAS, args.resplits, args.seed, args.risk) for m, df, _ in frames_from_args(args)]
    write_tables(parts, Path(args.out) / "tables")


if __name__ == "__main__":
    main()
