"""Source-based evidence for the parallel gold-answer flags (audit item 5). No LLM is loaded.

    .venv/bin/python -m analysis.gold_source_check [--k 100]

For each of the 500 parallel items, the English question is searched with BM25 over the MIRACL v1.0 English
Wikipedia corpus (src/retrieve.py, top k). The item counts as source-supported if a normalised English gold answer
occurs in a retrieved passage (title + text), and as supported in its top-1 article if it occurs in the passages of
the highest-ranked article. Reported by flag (ok / ambiguous / wrong). A flag can only be judged against what BM25
finds, so absence of support is weak evidence; the comparison of support rates across flags tests whether the
LLM-assigned flags track source evidence.
-> results/cache/gold_source_en_top{k}.jsonl, analysis/tables/gold_source_check.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from src.loaders import normalize_answer as N
from src.retrieve import get_retriever


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=100)
    a = ap.parse_args(argv)
    flags = pd.read_csv("data/processed/gold_flags_parallel.csv")
    en = {r["parallel_id"]: r for r in map(json.loads, open("data/processed/en.jsonl", encoding="utf-8"))
          if r.get("subset") == "parallel"}
    cache = Path(f"results/cache/gold_source_en_top{a.k}.jsonl")
    done = {r["parallel_id"]: r for r in map(json.loads, open(cache, encoding="utf-8"))} if cache.exists() else {}
    R = get_retriever("en")
    with open(cache, "a", encoding="utf-8") as f:
        for i, pid in enumerate(flags.parallel_id):
            if pid in done:
                continue
            q = en[pid]
            hits = R.search(q["question"], k=a.k)
            golds = [N(x) for x in (q.get("answers_en") or q["answers"]) if N(x)]
            texts = [N(h["title"] + " " + h["text"]) for h in hits]
            rank = next((j + 1 for j, t in enumerate(texts) if any(g in t for g in golds)), None)
            top_title = hits[0]["title"] if hits else ""
            top1 = any(any(g in t for g in golds) for h, t in zip(hits, texts) if h["title"] == top_title)
            rec = dict(parallel_id=pid, first_rank=rank, top1_article=bool(top1))
            f.write(json.dumps(rec) + "\n")
            done[pid] = rec
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(flags)}", flush=True)
    d = flags.merge(pd.DataFrame(done.values()), on="parallel_id")
    d["in_top5"] = d.first_rank.notna() & (d.first_rank <= 5)
    d[f"in_top{a.k}"] = d.first_rank.notna()
    rows = []
    for c, g in list(d.groupby("gold_flag")) + [("all", d)]:
        rows.append(dict(flag=c, n=len(g), in_top5=g.in_top5.mean(), **{f"in_top{a.k}": g[f"in_top{a.k}"].mean()},
                         top1_article=g.top1_article.mean()))
    ok, wr = d[d.gold_flag == "ok"], d[d.gold_flag == "wrong"]
    t = [[ok[f"in_top{a.k}"].sum(), (~ok[f"in_top{a.k}"]).sum()], [wr[f"in_top{a.k}"].sum(), (~wr[f"in_top{a.k}"]).sum()]]
    out = pd.DataFrame(rows).assign(fisher_p_ok_vs_wrong=fisher_exact(t)[1], k=a.k)
    out.to_csv("analysis/tables/gold_source_check.csv", index=False)
    print(out.to_string())


if __name__ == "__main__":
    main()
