"""Gold-answer recall@5, BM25 vs BM25 top-N reranked by bge-m3, on the rows of the rag_dense pass (CPU only).

    .venv/bin/python -m scripts.bge_m3_recall      # -> results/bge_m3_recall.csv

Same test as results/bm25_answer_recall.csv (scripts/cache_bm25.report): a row counts as a hit if any
normalised gold answer (row["answers"]) is a substring of the normalised concatenated title+text of the
top-5 hits. Rows: cal+test, gold filter ok (as the rag_dense jobs), restricted to ids present in the
rerank cache (so partial runs are reported on the rows actually done; n is in the CSV).
"""
import json
from pathlib import Path

from src.generate import select_items
from src.loaders import normalize_answer as N
from src.rerank import load_cache

ROOT = Path(__file__).resolve().parent.parent
BM25 = ROOT / "results" / "cache" / "bm25"
OUT = ROOT / "results" / "bge_m3_recall.csv"


def hit(row, hits) -> int:
    t = N(" ".join(h["title"] + " " + h["text"] for h in hits[:5]))
    return int(any(N(a) and N(a) in t for a in row["answers"]))


def main(langs=("en", "hi", "te", "bn")):
    lines = ["lang,subset,n,bm25_answer_in_top5,bge_m3_answer_in_top5,bm25_recall5,bge_m3_recall5,n_candidates"]
    for lang in langs:
        dense = load_cache(lang)
        bm25 = {r["id"]: r for r in map(json.loads, open(BM25 / f"{lang}.jsonl", encoding="utf-8"))}
        rows = [r for r in select_items({"lang": lang, "split": "cal,test", "gold_filter": "ok"}) if r["id"] in dense]
        ncand = sorted({dense[r["id"]]["n_candidates"] for r in rows})
        for sub in ("native", "parallel", "all"):
            rs = [r for r in rows if sub == "all" or r["subset"] == sub]
            if not rs:
                continue
            b = sum(hit(r, bm25[r["id"]]["hits"]) for r in rs)
            d = sum(hit(r, dense[r["id"]]["hits"]) for r in rs)
            lines.append(f"{lang},{sub},{len(rs)},{b},{d},{b / len(rs):.3f},{d / len(rs):.3f},"
                         f"{'/'.join(map(str, ncand))}")
    OUT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
