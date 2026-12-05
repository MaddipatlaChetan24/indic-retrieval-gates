"""Refit bootstrap for the head-to-head comparisons other than LAG - max entropy (audit item 11).
Saved outputs only; no LLM is loaded.

    python -m analysis.refit_more --results results --out analysis --models qwen2.5-7b --reps 200 --no-summary
    python -m analysis.refit_more --models llama3.1-8b --reps 200 --no-summary
    python -m analysis.refit_more --summary-only

Same resampling as analysis/referee3.py part B: replicate r draws default_rng([seed, r]), resamples questions
(parallel items by key jointly across languages, native items within language), draws a new fold seed and repeats
the whole 5-fold cross-fit on the resample, refitting the English probe, the English-trained gate (gate_en), the
per-language gate (gate_lang) and every threshold in every fold. Duplicated questions share a fold and the probe
uses group-aware inner CV (referee3.lean_score). Per replicate and language it records:

  acc:full_lang-always, acc:full_lang-en_only, acc:en_gate+lang_thr-en_only   (CRC thresholds, alpha = 0.2;
                                                                              X.settings_table, as panel.crossfit)
  acc:tuned_gate_lang-always, acc:tuned_max_entropy-always                  (accuracy-tuned on fold cal rows,
                                                                              referee3.tune_tau)
  auc_within_error:gate_lang-max_entropy                                    (pooled held-out rows)

Replicate rep = -1 is the unresampled cross-fit with fold seed 13 (the published point estimates).
-> analysis/cache/refit_more__{model}.csv, analysis/tables/refit_more.csv
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import experiments as X
from analysis import panel as PN
from analysis import referee3 as R3
from analysis import scoring as S
from analysis.experiments import labelled
from analysis.load import LANG_ORDER
from src.gate import FAMILIES, feature_columns

SEED = 13
ALPHA = 0.2
INDIC = ["hi", "te", "bn"]
PAIRS = [("full_lang", "always"), ("full_lang", "en_only"), ("en_gate+lang_thr", "en_only")]


def _score(dk, hidden, seed, groups):
    dk = R3.lean_score(dk, hidden, seed, groups)
    en = dk["lang"].eq("en").to_numpy()
    fams = [f for f in FAMILIES if feature_columns(dk, [f])]
    en_cols = feature_columns(dk, [f for f in fams if f != "xling"])
    dk["score__gate_en"] = S._fit_predict(dk, dk["split"].eq("train").to_numpy() & en, np.ones(len(dk), bool),
                                          en_cols, "helps", "lr", seed)
    return dk


def crossfit_stats(df, hidden, fold_seed, model_seed=SEED, groups=None, k=5):
    base = R3._base(df)
    fold = PN.assign_folds(base, k, fold_seed).to_numpy()
    acc = {}      # (lang, setting) -> list of correct arrays over folds
    held = []
    for f in range(k):
        dk = base.copy()
        dk["split"] = np.where(fold == f, "test", np.where(fold == (f + 1) % k, "cal", "train"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dk = _score(dk, hidden, model_seed, groups)
            _, dec = X.settings_table(dk, {}, (ALPHA,), "fnr", single=("max_entropy",))
        for (a, l, s), (ids, corr, ret) in dec.items():
            acc.setdefault((l, s), []).append(np.asarray(corr, float))
        d = labelled(dk)
        for l in d.lang.unique():
            c, t = d[(d.split == "cal") & (d.lang == l)], d[(d.split == "test") & (d.lang == l)]
            for m in ("gate_lang", "max_entropy"):
                col = f"score__{m}"
                tau, _, _ = R3.tune_tau(*R3._cal_arrays(c, col))
                r = R3._apply(t[col].to_numpy(float), tau)
                acc.setdefault((l, f"tuned_{m}"), []).append(np.where(r, t.rag_in_acc, t.cb_in_acc).astype(float))
        held.append(d[d.split == "test"][["lang", "helps", "cb_wrong", "score__gate_lang", "score__max_entropy"]])
    acc = {key: np.concatenate(v).mean() for key, v in acc.items()}
    H = pd.concat(held, ignore_index=True)
    out = {}
    for l in [x for x in LANG_ORDER if x in set(H.lang)]:
        for a, b in PAIRS:
            if (l, a) in acc and (l, b) in acc:
                out[(l, f"acc:{a}-{b}")] = acc[(l, a)] - acc[(l, b)]
        for m in ("gate_lang", "max_entropy"):
            out[(l, f"acc:tuned_{m}-always")] = acc[(l, f"tuned_{m}")] - acc[(l, "always")]
        we = H[(H.lang == l) & H.cb_wrong.astype(bool)]
        pos = we.helps.astype(bool).to_numpy()
        out[(l, "auc_within_error:gate_lang-max_entropy")] = (
            PN.auc_pt(pos, ~pos, we.score__gate_lang.to_numpy(float))
            - PN.auc_pt(pos, ~pos, we.score__max_entropy.to_numpy(float)))
    return out


def compute(model, df, hidden, reps, part: Path, seed=SEED):
    """Resumable: replicates already in `part` are skipped; each finished replicate is appended at once."""
    done = set(pd.read_csv(part).rep) if part.exists() else set()

    def save(r, stats):
        pd.DataFrame([dict(rep=r, lang=l, stat=s, value=v, model=model) for (l, s), v in stats.items()]).to_csv(
            part, mode="a", header=not part.exists(), index=False)

    if -1 not in done:
        save(-1, crossfit_stats(df, hidden, SEED, seed))
    for r in range(reps):
        if r in done:
            continue
        rng = np.random.default_rng([seed, r])
        db, hb, g = R3.boot_sample(df, hidden, rng)
        fs = int(rng.integers(0, 2**31 - 1))
        save(r, crossfit_stats(db, hb, fs, seed, g))
        if (r + 1) % 10 == 0:
            print(f"  [{model}] refit bootstrap {r + 1}/{reps}", flush=True)


def summarise(cache: Path, tdir: Path) -> pd.DataFrame:
    R = pd.concat([pd.read_csv(f) for f in sorted(cache.glob("refit_more__*.csv"))], ignore_index=True)
    models = list(R.model.unique())
    groups = [(m, l, [m], [l]) for m in models for l in LANG_ORDER if l in set(R.lang)]
    groups += [(m, "indic_mean", [m], INDIC) for m in models]
    if len(models) == 2:
        groups += [("7b+8b_mean", "indic_mean", models, INDIC)]
    rows = []
    for stat in R.stat.unique():
        for name, lname, ms, ls in groups:
            sel = R[(R.stat == stat) & R.model.isin(ms) & R.lang.isin(ls)]
            cnt = sel.groupby("rep")["value"].agg(["mean", "size"])
            cnt = cnt[cnt["size"] == len(ms) * len(ls)]["mean"]
            if cnt.empty or -1 not in cnt.index:
                continue
            v = cnt.drop(index=-1).to_numpy(float)
            v = v[np.isfinite(v)]
            rows.append(dict(stat=stat, model=name, lang=lname, point=cnt.loc[-1], reps=len(v),
                             refit_mean=v.mean(), refit_lo=np.quantile(v, .025), refit_hi=np.quantile(v, .975),
                             share_gt0=(v > 0).mean(), excludes_0=bool(np.quantile(v, .025) > 0 or np.quantile(v, .975) < 0)))
    out = pd.DataFrame(rows)
    out.to_csv(tdir / "refit_more.csv", index=False)
    return out


def main(argv=None):
    from analysis.frames import add_common_args
    from analysis.load import discover
    from analysis import offline_baselines as OB
    ap = add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--no-summary", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args(argv)
    np.seterr(all="ignore")
    tdir, cache = Path(args.out) / "tables", Path(args.out) / "cache"
    if not args.summary_only:
        models = args.models or [m for m in discover(Path(args.results))]
        for m, (df, hidden, info, _) in PN.load_frames(args, models).items():
            df, _ = OB.add_scores(df, Path(args.hits_dir), False, cache, args.seed)
            compute(m, df, hidden, args.reps, cache / f"refit_more__{m}.csv", args.seed)
    if not args.no_summary:
        print(summarise(cache, tdir).to_string())


if __name__ == "__main__":
    main()
