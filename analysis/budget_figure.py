"""Figure 2 with pointwise 95% bootstrap bands and panel labels (review, E6). No LLM.

    .venv/bin/python -m analysis.budget_figure

Curves exactly as experiments.budget_curves (fixed test split, 151 questions per language). Bands: for LAG
(per-language) and maximum entropy, the 2.5th-97.5th percentile of the curve at each passage-injection rate over
1,000 resamples of test questions with gate scores fixed. Panels are labelled (a)-(d) for Qwen2.5-7B and (e)-(h)
for Llama-3.1-8B.
-> analysis/tables/budget_curve_bands.csv, analysis/figures/budget_curves__{model}.pdf
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import experiments as X
from analysis import figures as F
from analysis import panel as PN
from analysis.experiments import labelled
from analysis.scoring import score_all

BAND = ["gate_lang", "max_entropy"]


def bands(df, n_boot=1000, seed=13):
    test = labelled(df)
    test = test[test.split == "test"]
    rng = np.random.default_rng(seed)
    rows = []
    for l, g in test.groupby("lang", sort=False):
        cb, rag = g.cb_in_acc.to_numpy(float), g.rag_in_acc.to_numpy(float)
        idx = rng.integers(0, len(g), (n_boot, len(g)))
        for m in BAND:
            s = g[f"score__{m}"].to_numpy(float)
            C = np.array([X.curve(cb[i], rag[i], s[i]) for i in idx])
            lo, hi = np.quantile(C, [.025, .975], axis=0)
            rows += [dict(lang=l, method=m, budget=b, lo=a, hi=c) for b, a, c in zip(X.GRID, lo, hi)]
    return pd.DataFrame(rows)


def main(argv=None):
    from analysis.frames import add_common_args
    from analysis import offline_baselines as OB
    args = add_common_args(argparse.ArgumentParser(description=__doc__)).parse_args(argv)
    out, allb = Path(args.out), []
    for start, (m, (df, hidden, info, _)) in zip((0, 4), PN.load_frames(args, ["qwen2.5-7b", "llama3.1-8b"]).items()):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df, _ = score_all(df, hidden, args.seed, ablations=False)
        cv, _ = X.budget_curves(df, 10)
        old = pd.read_csv(out / "tables" / "budget_curves.csv")
        old = old[old.model == m].drop(columns="model")
        mg = cv.merge(old, on=["lang", "method", "budget"], suffixes=("", "_pub"))
        assert np.allclose(mg.acc_in, mg.acc_in_pub, atol=1e-12), "curves differ from the published ones"
        b = bands(df)
        allb.append(b.assign(model=m))
        F.budget_curves(cv, pd.DataFrame(), out / "figures" / f"budget_curves__{m}.pdf", bands=b, panel_start=start)
        print(f"[{m}] figure written; curves match budget_curves.csv ({len(mg)} points)", flush=True)
    pd.concat(allb).to_csv(out / "tables" / "budget_curve_bands.csv", index=False)


if __name__ == "__main__":
    main()
