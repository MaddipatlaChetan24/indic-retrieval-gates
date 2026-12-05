"""Leakage and overlap checks for the fixed split and the cross-fitting folds, plus split manifests (review, Major 6).
No LLM is loaded.

    .venv/bin/python -m analysis.split_checks

Checks (each is an assertion; the script fails if one does not hold):
  1. every parallel item has the same fixed split (train / cal / test) in all four languages;
  2. in the cross-fit (fold seed 13) every question key, i.e. a parallel item in all languages or a native question,
     lies in exactly one fold, so the English twin of a held-out Indic question is never in that fold's training rows;
  3. the same holds in refit-bootstrap replicates, where all copies of a resampled key share a fold (checked on the
     first 20 replicates of referee3.boot_sample with the fold rule of panel.assign_folds);
  4. probe inputs: English training rows are scored out of fold (src/probe.probe_scores), and no held-out row's
     English twin is among the probe's training rows (follows from 2).
Duplicates: questions whose normalised text occurs more than once within a language are counted and their splits
compared (reported, not asserted).
-> data/processed/split_manifest.csv (id, lang, subset, key, fixed split, cross-fit fold), analysis/tables/split_checks.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from analysis import panel as PN
from analysis import referee3 as R3
from src.loaders import normalize_answer as N

LANGS = ["en", "hi", "te", "bn"]


def main(argv=None):
    from analysis.frames import add_common_args
    args = add_common_args(argparse.ArgumentParser(description=__doc__)).parse_args(argv)
    rows = []
    D = pd.concat([pd.read_json(f"data/processed/{l}.jsonl", lines=True) for l in LANGS], ignore_index=True)
    D["key"] = PN.qkey(D)
    sp = D.groupby("key").split.nunique()
    assert (sp == 1).all(), sp[sp > 1].head()
    rows.append(dict(check="fixed split constant within question key", n_keys=len(sp), violations=int((sp > 1).sum())))

    df = PN.load_frames(args, ["qwen2.5-7b"])["qwen2.5-7b"][0]
    fold = PN.assign_folds(df, 5, 13)
    k = pd.DataFrame(dict(key=PN.qkey(df).to_numpy(), fold=fold.to_numpy(), lang=df.lang.to_numpy()))
    nf = k.groupby("key").fold.nunique()
    assert (nf == 1).all()
    rows.append(dict(check="cross-fit (seed 13): one fold per question key", n_keys=len(nf), violations=int((nf > 1).sum())))
    multi = k.groupby("key").lang.nunique()
    rows.append(dict(check="cross-fit: keys present in all four languages (parallel)", n_keys=int((multi == 4).sum()),
                     violations=0))

    viol = 0
    for r in range(20):
        rng = np.random.default_rng([13, r])
        db, _, g = R3.boot_sample(df, {}, rng)          # same draw as the refit bootstrap
        fs = int(rng.integers(0, 2**31 - 1))
        f = PN.assign_folds(R3._base(db), 5, fs)         # same fold rule as referee3.crossfit_rows
        viol += int((pd.DataFrame(dict(g=g, fold=f.to_numpy())).groupby("g").fold.nunique() > 1).sum())
    assert viol == 0
    rows.append(dict(check="refit bootstrap (20 replicates): all copies of a key in one fold", n_keys=20, violations=viol))

    held = k[k.fold == 0]
    train_en = set(k[(k.fold.isin([2, 3, 4])) & (k.lang == "en")].key)
    leak = int(held[held.lang != "en"].key.isin(train_en).sum())
    assert leak == 0
    rows.append(dict(check="held-out Indic rows whose English twin trains the probe (fold 0)", n_keys=len(held),
                     violations=leak))

    D["qnorm"] = D.question.map(N)
    dup = D.groupby(["lang", "qnorm"]).agg(n=("id", "size"), splits=("split", "nunique")).reset_index()
    dup = dup[dup.n > 1]
    rows.append(dict(check="duplicate question texts within a language (reported)", n_keys=len(dup),
                     violations=int((dup.splits > 1).sum())))
    man = df[["id", "lang", "subset"]].assign(key=k.key.to_numpy(), crossfit_fold_seed13=k.fold.to_numpy())
    man = man.merge(D[["id", "lang", "split"]].rename(columns={"split": "fixed_split"}), on=["id", "lang"], how="left")
    man.to_csv("data/processed/split_manifest.csv", index=False)
    out = pd.DataFrame(rows)
    out.to_csv("analysis/tables/split_checks.csv", index=False)
    print(out.to_string())
    if len(dup):
        print(dup.head(20).to_string())


if __name__ == "__main__":
    main()
