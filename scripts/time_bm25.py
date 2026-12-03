"""Time real BM25 searches on the local MIRACL Lucene indexes (PANEL_REVIEW.md item 15). CPU only, no LLM.

    .venv/bin/python -m scripts.time_bm25 --n 100 --out results/bm25_search_timing.csv

The RAG runs served hits from results/cache/bm25, so their retrieval_latency_s is a cache lookup, not a search. This
script times LuceneSearcher.search(query, k=5) plus fetching the five documents (exactly src.retrieve.Retriever.search)
for a seeded random sample of n questions per language, after 5 warm-up queries (JVM/index warm-up excluded).
Single thread, same machine as the generation runs. One row per timed query.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--langs", nargs="+", default=["en", "hi", "te", "bn"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default="results/bm25_search_timing.csv")
    args = ap.parse_args(argv)
    from src.retrieve import get_retriever
    rows = []
    for lang in args.langs:
        qs = [json.loads(x) for x in open(Path(args.data) / f"{lang}.jsonl", encoding="utf-8") if x.strip()]
        rng = np.random.default_rng(args.seed)
        pick = [qs[i] for i in rng.choice(len(qs), min(args.n, len(qs)), replace=False)]
        r = get_retriever(lang)
        for q in qs[:5]:
            r.search(q["question"], k=5)
        for q in pick:
            t = time.perf_counter()
            hits = r.search(q["question"], k=5)
            rows.append(dict(lang=lang, id=q["id"], search_s=time.perf_counter() - t, n_hits=len(hits)))
        print(lang, f"median {np.median([x['search_s'] for x in rows if x['lang'] == lang]):.4f}s", flush=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
