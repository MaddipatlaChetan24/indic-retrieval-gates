"""Cache top-5 BM25 hits for every question (CPU only) -> results/cache/bm25/{lang}.jsonl.

    .venv/bin/python -m scripts.cache_bm25 --langs en hi te bn

Row: {id, query, hits: [{docid, title, text, score}]}. Query = row["question"] (the Indic question for
Indic rows), exactly what the RAG pass sends to src.retrieve. Resumable (skips cached ids).
"""
import argparse
import json
import time
from pathlib import Path

from src.loaders import load_lang
from src.retrieve import get_retriever

OUT = Path(__file__).resolve().parent.parent / "results" / "cache" / "bm25"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=["en", "hi", "te", "bn"])
    ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for lang in a.langs:
        p = OUT / f"{lang}.jsonl"
        done = {json.loads(x)["id"] for x in open(p, encoding="utf-8")} if p.exists() else set()
        rows = [r for r in load_lang(lang) if r["id"] not in done]
        print(f"{lang}: {len(done)} cached, {len(rows)} to do", flush=True)
        if not rows:
            continue
        r = get_retriever(lang)
        t0 = time.time()
        with open(p, "a", encoding="utf-8") as f:
            for i, row in enumerate(rows, 1):
                hits = r.search(row["question"], k=a.k)
                f.write(json.dumps({"id": row["id"], "query": row["question"], "hits": hits},
                                   ensure_ascii=False) + "\n")
                if i % 200 == 0 or i == len(rows):
                    f.flush()
                    print(f"{lang}: {i}/{len(rows)} ({(time.time() - t0) / i:.3f}s/q)", flush=True)


def report(langs):
    """Diagnostic: share of questions with a normalized gold answer string inside the top-5 hits
    -> results/bm25_answer_recall.csv (lang, subset, n, answer_in_top5)."""
    from src.loaders import normalize_answer as N
    lines = ["lang,subset,n,answer_in_top5"]
    for lang in langs:
        p = OUT / f"{lang}.jsonl"
        if not p.exists():
            continue
        cache = {r["id"]: r for r in map(json.loads, open(p, encoding="utf-8"))}
        for sub in ["native", "parallel"]:
            rows = [r for r in load_lang(lang, subset=sub) if r["id"] in cache]
            hit = 0
            for r in rows:
                t = N(" ".join(h["title"] + " " + h["text"] for h in cache[r["id"]]["hits"]))
                hit += any(N(a) and N(a) in t for a in r["answers"])
            lines.append(f"{lang},{sub},{len(rows)},{hit}")
    out = OUT.parent.parent / "bm25_answer_recall.csv"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
    report(["en", "hi", "te", "ta", "bn"])
