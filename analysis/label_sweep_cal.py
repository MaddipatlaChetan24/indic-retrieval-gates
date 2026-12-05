"""Label-budget sweep with a calibration pool disjoint from all gate and probe training (review, Major 13). No LLM.

    .venv/bin/python -m analysis.label_sweep_cal [--models qwen2.5-7b llama3.1-8b]

Same as experiments.label_sweep (English-trained gate_en, per-language CRC threshold from k labelled questions of
the language, 50 draws without replacement, evaluated on the fixed test split), except that the pool is the
calibration split only in every language. Parallel items share their split across languages, so no pooled question
or its English version was used to train the English gate or the probe. Sizes: 25, 50, 100 and the whole pool.
Also records the number of helps questions in the pool and, per draw, in the sample.
-> analysis/tables/label_sweep_cal.csv, analysis/figures/label_sweep_cal__{model}.pdf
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
from analysis.experiments import labelled, outcome
from analysis.scoring import score_all
from src.conformal import crc_threshold

SEED = 13
SIZES = (25, 50, 100)


def sweep(df, alphas=(0.1, 0.2, 0.3), reps=50, score="gate_en", seed=SEED):
    d = labelled(df)
    rng = np.random.default_rng(seed)
    rows = []
    for l in [x for x in ["en", "hi", "te", "bn"] if x in set(d.lang)]:
        test = d[(d.lang == l) & (d.split == "test")]
        pool = d[(d.lang == l) & (d.split == "cal")]
        s_pool, h_pool = pool[f"score__{score}"].to_numpy(float), pool["helps"].to_numpy(float)
        s_test = test[f"score__{score}"].to_numpy(float)
        for alpha in alphas:
            for k in list(SIZES) + [len(pool)]:
                full = k == len(pool)
                res = []
                for _ in range(1 if full else reps):
                    idx = np.arange(len(pool)) if full else rng.choice(len(pool), k, replace=False)
                    tau = crc_threshold(s_pool[idx], h_pool[idx], alpha, "fnr")
                    o = outcome(test, s_test > tau)
                    res.append((o["fnr"], o["budget"], o["acc_in"], h_pool[idx].sum()))
                r = np.array(res, float)
                rows.append(dict(lang=l, alpha=alpha, k=k, k_label="all" if full else str(k), pool=len(pool),
                                 pool_pos=int(h_pool.sum()), reps=len(r), n_test=len(test), n_test_pos=int(test.helps.sum()),
                                 sample_pos_mean=r[:, 3].mean(), fnr_mean=np.nanmean(r[:, 0]), fnr_sd=np.nanstd(r[:, 0]),
                                 budget_mean=r[:, 1].mean(), budget_sd=r[:, 1].std(), acc_mean=r[:, 2].mean(),
                                 acc_sd=r[:, 2].std()))
    return pd.DataFrame(rows)


def main(argv=None):
    from analysis.frames import add_common_args
    args = add_common_args(argparse.ArgumentParser(description=__doc__)).parse_args(argv)
    models = args.models or ["qwen2.5-7b", "llama3.1-8b"]
    out = []
    for start, (m, (df, hidden, info, _)) in zip((0, 2), PN.load_frames(args, models).items()):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df, _ = score_all(df, hidden, args.seed, ablations=False)
        t = sweep(df).assign(model=m)
        out.append(t)
        F.label_sweep(t.assign(k=t.k_label.map(lambda s: 10**6 if s == "all" else int(s))),
                      Path(args.out) / "figures" / f"label_sweep_cal__{m}.pdf", panel_start=start)
    T = pd.concat(out, ignore_index=True)
    T.to_csv(Path(args.out) / "tables" / "label_sweep_cal.csv", index=False)
    print(T[T.alpha == 0.2][["model", "lang", "k_label", "pool", "pool_pos", "sample_pos_mean", "fnr_mean", "budget_mean",
                              "acc_mean"]].round(3).to_string())


if __name__ == "__main__":
    main()
