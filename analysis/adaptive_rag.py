"""Adaptive-RAG classifier baseline table without a full make_all rerun (make_all writes the same table).

    python -m analysis.adaptive_rag --results results --out analysis [--models qwen2.5-7b llama3.1-8b]

Loads the frame exactly as make_all does (gold filter ok), adds single-signal scores (max entropy) and the
Adaptive-RAG score (frozen multilingual-E5-small on CPU, LR on pooled train, target closed-book wrong), and writes
{out}/tables/adaptive_rag.csv|.tex. No LLM is loaded.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import experiments as X
from analysis import offline_baselines as OB
from analysis.load import build_frame, discover, filter_gold
from analysis.scoring import add_single_scores
from analysis.tables import write
from src import evaluate


def table_for(results: Path, data: Path, model: str, hits_dir: Path, cache: Path, args) -> pd.DataFrame:
    df, hidden = build_frame(results, data, model, args.label_metric, hits_dir, use_consistency=False)
    df, _ = filter_gold(df, hidden, args.gold_filter)
    if "label" not in df or df["label"].isna().all():
        return pd.DataFrame()
    df = add_single_scores(df)
    df, _ = OB.add_scores(df, hits_dir, True, cache, args.seed)
    return X.adaptive_rag_table(df, args.alpha, args.risk, args.n_boot, args.seed).assign(model=model)


def tex_view(t: pd.DataFrame) -> pd.DataFrame:
    if t.empty:
        return t
    return pd.DataFrame(dict(
        model=t.model, lang=t.lang,
        auc_helps=[f"{a:.2f} [{b:.2f}, {c:.2f}]" for a, b, c in zip(t.auc_helps, t.auc_helps_lo, t.auc_helps_hi)],
        auc_cbw=[f"{a:.2f} [{b:.2f}, {c:.2f}]" for a, b, c in zip(t.auc_cbw, t.auc_cbw_lo, t.auc_cbw_hi)],
        acc_budget_fnr=[f"{a:.3f} / {b:.2f} / {c:.2f}" for a, b, c in zip(t.acc_in, t.budget, t.fnr)],
        budget_auc=[f"{a:.3f} [{b:.3f}, {c:.3f}]" for a, b, c in zip(t.budget_auc, t.budget_auc_lo, t.budget_auc_hi)],
        vs_max_entropy=[f"{a:+.3f} [{b:+.3f}, {c:+.3f}], p={d:.2f}" for a, b, c, d in
                        zip(t.budget_auc_diff_vs_max_entropy, t.diff_lo, t.diff_hi, t.diff_p_boot)]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="analysis")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--hits-dir", default="results/cache/bm25")
    ap.add_argument("--alpha", type=float, default=0.2)
    ap.add_argument("--risk", default="fnr")
    ap.add_argument("--label-metric", default="in_acc")
    ap.add_argument("--gold-filter", default="ok")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args(argv)
    np.seterr(all="ignore")
    evaluate.configure(script_robust=True, accept_en_aliases=True)
    models = args.models or list(discover(Path(args.results)))
    out = Path(args.out)
    t = pd.concat([table_for(Path(args.results), Path(args.data), m, Path(args.hits_dir), out / "cache", args)
                   for m in models], ignore_index=True)
    write(t, out / "tables", "adaptive_rag", caption="Adaptive-RAG classifier baseline", tex_df=tex_view(t))
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()
