"""Effectiveness check of the local BM25 indexes on the official MIRACL v1.0 dev queries (review, Major 10).
No LLM is loaded.

    .venv/bin/python -m analysis.bm25_miracl_dev

Uses the same searcher as every RAG run (src/retrieve.py: local Lucene index, language analyser, k1=0.9, b=0.4),
searches each dev topic for the top 100 passages and scores against the official dev qrels
(data/raw/miracl/{lang}/topics.dev.tsv, qrels.dev.tsv; relevance > 0 counts as relevant).
Metrics: nDCG@10, MRR@10, Recall@5, Recall@100, averaged over topics with at least one relevant passage.
-> analysis/tables/bm25_miracl_dev.csv
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.retrieve import get_retriever

LANGS = ["en", "hi", "te", "bn"]
RAW = Path("data/raw/miracl")


def _read(lang):
    topics = {r[0]: r[1] for r in csv.reader(open(RAW / lang / "topics.dev.tsv", encoding="utf-8"), delimiter="\t")}
    qrels = defaultdict(dict)
    for r in csv.reader(open(RAW / lang / "qrels.dev.tsv", encoding="utf-8"), delimiter="\t"):
        qrels[r[0]][r[2]] = int(r[3])
    return topics, qrels


def _scores(ranked, rel):
    gains = [1.0 if rel.get(d, 0) > 0 else 0.0 for d in ranked]
    n_rel = sum(1 for v in rel.values() if v > 0)
    dcg = sum(g / np.log2(i + 2) for i, g in enumerate(gains[:10]))
    idcg = sum(1 / np.log2(i + 2) for i in range(min(10, n_rel)))
    rr = next((1 / (i + 1) for i, g in enumerate(gains[:10]) if g), 0.0)
    return dict(ndcg10=dcg / idcg, mrr10=rr, recall5=sum(gains[:5]) / n_rel, recall100=sum(gains[:100]) / n_rel)


def main():
    rows = []
    for lang in LANGS:
        topics, qrels = _read(lang)
        R = get_retriever(lang)
        per = []
        for qid, q in topics.items():
            rel = qrels.get(qid, {})
            if not any(v > 0 for v in rel.values()):
                continue
            ranked = [h.docid for h in R.searcher.search(q, k=100)]
            per.append(_scores(ranked, rel))
        m = pd.DataFrame(per).mean()
        rows.append(dict(lang=lang, n_topics=len(per), **m.round(4).to_dict()))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv("analysis/tables/bm25_miracl_dev.csv", index=False)


if __name__ == "__main__":
    main()
