"""Scored analysis frame for one model, built exactly as analysis/make_all.py builds it (gold filter, cross-lingual
agreement from the cached encoder, probe, gates), for the stand-alone robustness scripts. No LLM is loaded."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from analysis.load import build_frame, discover, filter_gold
from analysis.scoring import score_all

DEFAULT_EMBED = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def scored_frame(results: Path, data: Path, model: str, cache: Path, seed: int = 13, label_metric: str = "in_acc",
                 gold_filter: str = "ok", hits_dir: Path | None = Path("results/cache/bm25"),
                 embed_model: str | None = DEFAULT_EMBED, ablations: bool = False) -> tuple[pd.DataFrame, dict]:
    from analysis.make_all import _xling  # lazy: make_all imports this package's modules
    df, hidden = build_frame(Path(results), Path(data), model, label_metric, hits_dir, use_consistency=False)
    if df.empty:
        return df, {}
    df, hidden = filter_gold(df, hidden, gold_filter)
    df, _ = _xling(df, None if embed_model in (None, "none") else embed_model,
                   Path(cache) / f"emb_{model.replace('/', '_')}.npz")
    if "label" not in df or df["label"].isna().all():
        return df, {}
    return score_all(df, hidden, seed, ablations=ablations)


def add_common_args(ap):
    ap.add_argument("--results", default="results")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="analysis")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--hits-dir", default="results/cache/bm25")
    ap.add_argument("--embed-model", default=DEFAULT_EMBED)
    ap.add_argument("--label-metric", default="in_acc")
    ap.add_argument("--gold-filter", default="ok")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--strict-match", action="store_true")
    ap.add_argument("--no-en-aliases", action="store_true")
    return ap


def frames_from_args(args):
    """Yield (model, df, info) for every discovered (or requested) model with gain labels."""
    from src import evaluate
    evaluate.configure(script_robust=not args.strict_match, accept_en_aliases=not args.no_en_aliases)
    models = args.models or list(discover(Path(args.results)))
    for m in models:
        print(f"[{m}] loading + scoring")
        df, info = scored_frame(Path(args.results), Path(args.data), m, Path(args.out) / "cache", args.seed,
                                args.label_metric, args.gold_filter, Path(args.hits_dir), args.embed_model)
        if info or ("label" in df and df["label"].notna().any()):
            yield m, df, info
