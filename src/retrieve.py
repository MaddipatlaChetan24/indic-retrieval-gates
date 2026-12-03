"""BM25 retrieval (owner: data-engineer). Fixed for all methods.

MIRACL v1.0 Lucene index per language: data/indexes/miracl-v1.0-{lang}, built by
scripts/build_bm25_index.py from the MIRACL corpus (same corpus/doc count as Pyserini's prebuilt
miracl-v1.0-{lang}); raises if the local index is missing (no automatic download).
Language-specific Lucene analyzer, Pyserini default BM25 (k1=0.9, b=0.4). Needs JDK 21.

    .venv/bin/python -m src.retrieve --verify          # one real query per language
    .venv/bin/python -m src.retrieve --lang hi --query "भारत की राजधानी क्या है?"
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("JAVA_HOME", "/opt/homebrew/opt/openjdk@21/libexec/openjdk.jdk/Contents/Home")

PREBUILT = {l: f"miracl-v1.0-{l}" for l in ("en", "hi", "te", "bn")}
# Tamil is not in MIRACL: no prebuilt index exists (see results/coverage.csv).
LOCAL = Path(__file__).resolve().parent.parent / "data" / "indexes"


class Retriever:
    def __init__(self, lang: str):
        if lang not in PREBUILT:
            raise ValueError(f"no prebuilt MIRACL BM25 index for '{lang}' (have {sorted(PREBUILT)})")
        from pyserini.search.lucene import LuceneSearcher
        self.lang = lang
        local = LOCAL / PREBUILT[lang]
        if not local.exists():  # never silently download a 17.7 GB prebuilt index mid-run
            raise FileNotFoundError(f"{local} missing: run `.venv/bin/python -m scripts.build_bm25_index --langs {lang}`")
        self.index = str(local)
        self.searcher = LuceneSearcher(self.index)
        self.searcher.set_language(lang)

    def search(self, query: str, k: int = 5) -> list[dict]:
        out = []
        for h in self.searcher.search(query, k=k):
            raw = h.lucene_document.get("raw") if h.lucene_document is not None else None
            if raw is None:
                raw = self.searcher.doc(h.docid).raw()
            d = json.loads(raw)
            out.append({"docid": h.docid, "title": d.get("title", ""),
                        "text": d.get("text", d.get("contents", "")), "score": float(h.score)})
        return out


@lru_cache(maxsize=None)
def get_retriever(lang: str) -> Retriever:
    return Retriever(lang)


def _verify(langs):
    from src.loaders import load_lang, normalize_answer
    for lang in langs:
        rows = load_lang(lang, subset="native")
        r = get_retriever(lang)
        hit = 0
        sample = rows[:20]
        for row in sample:
            hits = r.search(row["question"], k=5)
            text = normalize_answer(" ".join(h["title"] + " " + h["text"] for h in hits))
            hit += any(normalize_answer(a) and normalize_answer(a) in text for a in row["answers"])
        top = r.search(sample[0]["question"], k=5)
        print(f"[{lang}] index={r.index} q={sample[0]['question']!r} gold={sample[0]['answers']}")
        for h in top:
            print(f"   {h['docid']:>14} {h['score']:7.3f} {h['title'][:40]} | {h['text'][:80]}")
        print(f"[{lang}] gold answer string in top-5 for {hit}/{len(sample)} native questions")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang")
    ap.add_argument("--query")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--langs", nargs="+", default=list(PREBUILT))
    a = ap.parse_args()
    if a.verify:
        _verify(a.langs)
    else:
        for h in get_retriever(a.lang).search(a.query, k=a.k):
            print(json.dumps(h, ensure_ascii=False))
