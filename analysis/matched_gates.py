"""Matched cross-fitted comparison of simple and learned gates (review, Major 2-4, 12). Saved outputs only; no LLM.

    .venv/bin/python -m analysis.matched_gates [--models qwen2.5-7b llama3.1-8b] [--n-boot 1000]

Every gate is fitted per language on the same five cross-fitting folds as panel.crossfit (fold seed 13; parallel
items share a fold across languages): train = three folds, cal = one, test = one, each fold held out once.
Gates (logistic regression on standardised features, per language, target helps unless stated):
  bm25, question, bm25+question       feature-family subsets (retrieval-side and question-only)
  entropy_gate                        logit family (mean/max entropy, perplexity)
  lag_no_xling, lag                   all families without / with cross-lingual disagreement (lag = gate_lang)
  twopart_marginal                    p(cb wrong | logit, probe) * p(RAG right | bm25, question)  (ranking score)
  twopart_conditional                 p(cb wrong | ...) * p(RAG right | cb wrong, bm25, question), second head fitted
                                      only on training rows answered wrongly closed-book: p(helps) by the chain rule
  gain_minus_harm                     p(helps | all) - p(hurts | all)
  max_entropy                         untrained reference
Metrics on held-out rows: gain ROC-AUC, gain average precision (AUPRC; prevalence = share of helps), within-error
AUC (helps vs useless), passage-injection curve area (fold-weighted, as Table 5), and accuracy minus Always-RAG with
the threshold tuned for accuracy on each fold's cal rows (referee3.tune_tau). Paired differences against lag and
against max_entropy: 95% intervals from a cluster bootstrap over questions (parallel keys jointly across languages)
with fold models fixed; accuracy differences also get a TOST equivalence test at +-.02 (90% interval inside).
-> analysis/tables/matched_gates.csv (metrics), matched_gates_diff.csv (paired differences)
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from analysis import experiments as X
from analysis import panel as PN
from analysis import referee3 as R3
from analysis import scoring as S
from analysis.experiments import labelled
from analysis.load import LANG_ORDER
from src.gate import FAMILIES, feature_columns

SEED = 13
INDIC = ["hi", "te", "bn"]
GATES = ["bm25", "question", "bm25+question", "entropy_gate", "lag_no_xling", "lag", "twopart_marginal",
         "twopart_conditional", "gain_minus_harm", "max_entropy"]
SUBSETS = {"bm25": ["bm25"], "question": ["question"], "bm25+question": ["bm25", "question"],
           "entropy_gate": ["logit"], "lag_no_xling": ["logit", "probe", "bm25", "question"]}


def _per_lang(dk, train, cols_of, target, seed):
    out = np.full(len(dk), np.nan)
    for l in dk["lang"].unique():
        lm = dk["lang"].eq(l).to_numpy()
        cols = cols_of(l)
        if cols:
            out[lm] = S._fit_predict(dk, train & lm, lm, cols, target, "lr", seed)[lm]
    return out


def score_fold(dk, hidden, seed=SEED):
    dk = S.add_probe(dk, hidden, seed)             # probe_en_cbw for the two-part gate's error head
    dk = R3.lean_score(dk, hidden, seed)          # probe_en, single scores, score__gate_lang
    dk = S.add_twopart(dk, seed)
    dk["hurts"] = (dk["label"] == "hurts").astype(float).where(dk["label"].notna())
    train = dk["split"].eq("train").to_numpy()
    fams = [f for f in FAMILIES if feature_columns(dk, [f])]
    for name, sub in SUBSETS.items():
        dk[f"score__{name}"] = _per_lang(dk, train, lambda l, s=sub: feature_columns(dk, [f for f in s if f in fams]),
                                         "helps", seed)
    dk["score__lag"] = dk["score__gate_lang"]
    dk["score__twopart_marginal"] = dk.get("score__twopart_lang")
    rag_cols = feature_columns(dk, ["bm25", "question"])
    wrong = dk["cb_wrong"].eq(1).to_numpy()
    p_s_given_e = _per_lang(dk, train & wrong, lambda l: rag_cols, "rag_in_acc", seed)
    dk["score__twopart_conditional"] = dk["tp_cbw"] * p_s_given_e
    all_cols = lambda l: feature_columns(dk, [f for f in fams if not (l == "en" and f == "xling")])
    dk["score__gain_minus_harm"] = (_per_lang(dk, train, all_cols, "helps", seed)
                                    - _per_lang(dk, train, all_cols, "hurts", seed))
    return dk


def crossfit(df, hidden, k=5, fold_seed=SEED, seed=SEED):
    base = R3._base(df)
    fold = PN.assign_folds(base, k, fold_seed).to_numpy()
    out = []
    for f in range(k):
        dk = base.copy()
        dk["split"] = np.where(fold == f, "test", np.where(fold == (f + 1) % k, "cal", "train"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dk = score_fold(dk, hidden, seed)
        t = labelled(dk[dk.split.isin(["cal", "test"])])
        out.append(t[R3.KEEP + ["split"] + [f"score__{g}" for g in GATES]].assign(fold=f))
    R = pd.concat(out, ignore_index=True)
    R["key"] = PN.qkey(R).to_numpy()
    return R


def tuned_correct(R):
    """Per gate: held-out correctness with the threshold tuned for accuracy on the same fold's cal rows."""
    T = R[R.split == "test"].copy()
    for g in GATES:
        col, corr, ret = f"score__{g}", np.full(len(T), np.nan), np.zeros(len(T), bool)
        for (l, f), c in R[R.split == "cal"].groupby(["lang", "fold"]):
            tau, _, _ = R3.tune_tau(*R3._cal_arrays(c, col))
            m = ((T.lang == l) & (T.fold == f)).to_numpy()
            r = R3._apply(T.loc[m, col].to_numpy(float), tau)
            corr[m] = np.where(r, T.loc[m, "rag_in_acc"], T.loc[m, "cb_in_acc"])
            ret[m] = r
        T[f"corr__{g}"] = corr
        T[f"ret__{g}"] = ret
    return T


def metrics(T, g):
    s = T[f"score__{g}"].to_numpy(float)
    s = np.where(np.isnan(s), -np.inf, s)
    h = T.helps.to_numpy(bool)
    useless = (T.label == "useless").to_numpy()
    area = sum(len(gf) / len(T) * X.curve_auc(gf.cb_in_acc.to_numpy(float), gf.rag_in_acc.to_numpy(float),
                                              gf[f"score__{g}"].to_numpy(float)) for _, gf in T.groupby("fold"))
    fin = np.isfinite(s)
    return dict(auc_gain=PN.auc_pt(h, ~h, np.nan_to_num(s, neginf=-1e9)),
                auprc=float(average_precision_score(h[fin], s[fin])) if h[fin].any() else np.nan,
                auc_within=PN.auc_pt(h, useless, np.nan_to_num(s, neginf=-1e9)),
                area=area, acc_minus_always=float(np.nanmean(T[f"corr__{g}"]) - T.rag_in_acc.mean()))


def evaluate(T, model, n_boot, seed=SEED):
    rows, drows = [], []
    langs = [l for l in LANG_ORDER if l in set(T.lang)]
    pt = {l: {g: metrics(T[T.lang == l], g) for g in GATES} for l in langs}
    for l in langs:
        g0 = T[T.lang == l]
        for g in GATES:
            rows.append(dict(model=model, lang=l, gate=g, n=len(g0), n_helps=int(g0.helps.sum()),
                             prevalence=float(g0.helps.mean()), **pt[l][g]))
    # cluster bootstrap over question keys, parallel keys shared across languages; fold models fixed
    keys = sorted(set(T.key))
    pos = {k: i for i, k in enumerate(keys)}
    rows_of = [[] for _ in keys]
    for i, k in enumerate(T.key):
        rows_of[pos[k]].append(i)
    rng = np.random.default_rng(seed)
    B = {}
    for b in range(n_boot):
        draw = rng.integers(0, len(keys), len(keys))
        idx = np.concatenate([rows_of[j] for j in draw])
        Tb = T.iloc[idx]
        for l in langs:
            gb = Tb[Tb.lang == l]
            for g in GATES:
                for mname, v in metrics(gb, g).items():
                    B.setdefault((l, g, mname), []).append(v)
    for ref in ("lag", "max_entropy"):
        for g in [x for x in GATES if x != ref]:
            for mname in ("auc_gain", "auprc", "auc_within", "area", "acc_minus_always"):
                cells = [(l, [l]) for l in langs] + [("indic_mean", [l for l in INDIC if l in langs])]
                for name, ls in cells:
                    point = np.mean([pt[l][g][mname] - pt[l][ref][mname] for l in ls])
                    bd = np.mean([np.array(B[(l, g, mname)]) - np.array(B[(l, ref, mname)]) for l in ls], axis=0)
                    lo, hi = np.nanquantile(bd, [.025, .975])
                    lo90, hi90 = np.nanquantile(bd, [.05, .95])
                    drows.append(dict(model=model, lang=name, gate=g, vs=ref, metric=mname, diff=point, lo=lo, hi=hi,
                                      excludes_0=bool(lo > 0 or hi < 0),
                                      tost_02=bool(mname == "acc_minus_always" and lo90 > -.02 and hi90 < .02)
                                      if mname == "acc_minus_always" else None))
    # each gate's accuracy against Always-RAG, with TOST at +-.02
    for g in GATES:
        for name, ls in [(l, [l]) for l in langs] + [("indic_mean", [l for l in INDIC if l in langs])]:
            bd = np.mean([np.array(B[(l, g, "acc_minus_always")]) for l in ls], axis=0)
            lo, hi = np.nanquantile(bd, [.025, .975])
            lo90, hi90 = np.nanquantile(bd, [.05, .95])
            drows.append(dict(model=model, lang=name, gate=g, vs="always_rag", metric="acc", diff=float(np.mean(
                [pt[l][g]["acc_minus_always"] for l in ls])), lo=lo, hi=hi, excludes_0=bool(lo > 0 or hi < 0),
                tost_02=bool(lo90 > -.02 and hi90 < .02)))
    return pd.DataFrame(rows), pd.DataFrame(drows)


def main(argv=None):
    from analysis.frames import add_common_args
    from analysis import offline_baselines as OB
    ap = add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--rows-only", action="store_true", help="write the per-question cache only (no bootstrap)")
    args = ap.parse_args(argv)
    np.seterr(all="ignore")
    models = args.models or ["qwen2.5-7b", "llama3.1-8b"]
    tdir, cache = Path(args.out) / "tables", Path(args.out) / "cache"
    M, D = [], []
    for m, (df, hidden, info, _) in PN.load_frames(args, models).items():
        df, _ = OB.add_scores(df, Path(args.hits_dir), False, cache, args.seed)
        T = tuned_correct(crossfit(df, hidden))
        T.to_csv(cache / f"matched_gates_rows__{m}.csv", index=False)
        if args.rows_only:
            print(f"[{m}] rows written", flush=True)
            continue
        a, b = evaluate(T, m, args.n_boot)
        M.append(a), D.append(b)
        print(f"[{m}] done", flush=True)
    if args.rows_only:
        return
    pd.concat(M).to_csv(tdir / "matched_gates.csv", index=False)
    pd.concat(D).to_csv(tdir / "matched_gates_diff.csv", index=False)
    print(pd.concat(M).pivot_table(index=["model", "gate"], columns="lang", values=["area", "auc_within"]).round(3))


if __name__ == "__main__":
    main()
