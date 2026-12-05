"""Extend the LAG - max entropy refit bootstrap (referee3 part B) to more replicates (review, Major 7). No LLM.

    .venv/bin/python -m analysis.refit_extend --models qwen2.5-7b --reps 1000

Replicate r draws default_rng([seed, r]) exactly as referee3.refit_boot, so replicates 0..199 already in
analysis/cache/referee3_B__{model}.csv are kept and only the missing ones are computed. Each finished replicate is
appended at once to analysis/cache/referee3_B_extra__{model}.csv (resumable); at the end the rows are merged into
referee3_B__{model}.csv and `python -m analysis.referee3 --parts Bsum` re-summarises.
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import panel as PN
from analysis import referee3 as R3

SEED = 13


def main(argv=None):
    from analysis.frames import add_common_args
    ap = add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--reps", type=int, default=1000)
    args = ap.parse_args(argv)
    np.seterr(all="ignore")
    cache = Path(args.out) / "cache"
    from analysis import offline_baselines as OB
    for m, (df, hidden, info, _) in PN.load_frames(args, args.models).items():
        df, _ = OB.add_scores(df, Path(args.hits_dir), False, cache, args.seed)   # as referee3.main
        main_f, extra_f = cache / f"referee3_B__{m}.csv", cache / f"referee3_B_extra__{m}.csv"
        B = pd.read_csv(main_f)
        done = set(B[B.kind == "refit_boot"].rep)
        if extra_f.exists():
            done |= set(pd.read_csv(extra_f).rep)
        def rep(r):
            rng = np.random.default_rng([SEED, r])
            db, hb, g = R3.boot_sample(df, hidden, rng)
            fs = int(rng.integers(0, 2**31 - 1))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return fs, R3.area_diff(R3.crossfit_rows(db, hb, fs, SEED, lean=True, groups=g))
        fs0, d0 = rep(0)        # reproduces the cached replicate 0, so the extension continues the same sequence
        c0 = B[(B.kind == "refit_boot") & (B.rep == 0)].set_index("lang")["diff"]
        assert all(np.isclose(d0[l], c0[l], atol=1e-12) for l in c0.index), (d0, c0.to_dict())
        for r in [r for r in range(args.reps) if r not in done]:
            fs, d = rep(r)
            pd.DataFrame([dict(model=m, kind="refit_boot", rep=r, fold_seed=fs, lang=l, diff=v) for l, v in d.items()]
                         ).to_csv(extra_f, mode="a", header=not extra_f.exists(), index=False)
            if (r + 1) % 20 == 0:
                print(f"[{m}] refit bootstrap {r + 1}/{args.reps}", flush=True)
        X = pd.read_csv(extra_f) if extra_f.exists() else B.iloc[:0]
        out = pd.concat([B, X[~X.rep.isin(B[B.kind == "refit_boot"].rep)]], ignore_index=True)
        out.to_csv(main_f, index=False)
        print(f"[{m}] {out[out.kind == 'refit_boot'].rep.nunique()} refit replicates in {main_f}", flush=True)


if __name__ == "__main__":
    main()
