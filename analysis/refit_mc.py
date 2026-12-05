"""Monte Carlo error of the 200-replicate refit-bootstrap interval endpoints (review, Minor: replicate count).
Saved replicates only; no LLM.

    .venv/bin/python -m analysis.refit_mc

For each refit statistic pooled over the Indic cells (per model and both models), the 2.5% and 97.5% quantiles of
the 200 replicates are recomputed on 2,000 resamples of the replicates; their standard deviation is the Monte Carlo
standard error of each endpoint. Sources: analysis/cache/refit_more__{model}.csv, referee3_B__{model}.csv.
-> analysis/tables/refit_mc_error.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

INDIC = ["hi", "te", "bn"]
MODELS = ["qwen2.5-7b", "llama3.1-8b"]


def mc(v, rng, n=2000):
    lo, hi = np.quantile(v, [.025, .975])
    b = np.array([np.quantile(rng.choice(v, len(v)), [.025, .975]) for _ in range(n)])
    return dict(reps=len(v), lo=lo, hi=hi, mc_se_lo=b[:, 0].std(), mc_se_hi=b[:, 1].std())


def main():
    rng = np.random.default_rng(13)
    R = pd.concat([pd.read_csv(f"analysis/cache/refit_more__{m}.csv") for m in MODELS])
    R = R[(R.rep >= 0) & R.lang.isin(INDIC)]
    A = pd.concat([pd.read_csv(f"analysis/cache/referee3_B__{m}.csv") for m in MODELS])
    A = A[(A.kind == "refit_boot") & A.lang.isin(INDIC)].rename(columns={"diff": "value"}).assign(
        stat="area:gate_lang-max_entropy")
    rows = []
    for D in (A, R):
        for stat in D.stat.unique():
            for m in MODELS + ["both"]:
                sel = D[(D.stat == stat) & ((D.model == m) if m != "both" else True)]
                rows.append(dict(stat=stat, model=m, **mc(sel.groupby("rep").value.mean().to_numpy(float), rng)))
    out = pd.DataFrame(rows)
    out.to_csv("analysis/tables/refit_mc_error.csv", index=False)
    print(out.round(4).to_string())


if __name__ == "__main__":
    main()
