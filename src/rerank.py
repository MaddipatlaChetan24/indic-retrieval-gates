"""BM25 top-N -> BAAI/bge-m3 dense rerank -> top-k (robustness retriever "bm25+bge-m3").

Query = the question in its own language (same as the BM25 RAG pass). Passage = "title\ntext".
Score = cosine between L2-normalised bge-m3 dense (CLS) embeddings. Hits are cached per question to
results/cache/bge_m3_rerank/{lang}.jsonl (resumable, like scripts/cache_bm25.py):
    {id, query, n_candidates, hits: [{docid, title, text, score, bm25_score, bm25_rank}],
     bm25_latency_s, rerank_latency_s}
The embedding model runs on MPS when available, so cache filling happens inside GPU-locked queue jobs.
"""
from __future__ import annotations

import json
import time
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "results" / "cache" / "bge_m3_rerank"
MODEL = "BAAI/bge-m3"
MAX_SEQ_LEN = 512
BATCH = 32


@lru_cache(maxsize=1)
def get_encoder(device: str | None = None):
    import torch
    from sentence_transformers import SentenceTransformer

    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    enc = SentenceTransformer(MODEL, device=device)
    enc.max_seq_length = MAX_SEQ_LEN
    if device != "cpu":
        enc.half()
    return enc


def passage_text(h: dict) -> str:
    return f"{h.get('title', '')}\n{h.get('text', '')}".strip()


def rerank(query: str, cands: list[dict], k: int, encode) -> list[dict]:
    """Order BM25 candidates by cosine(query, title+text); ties keep BM25 order. `encode(texts)` must
    return L2-normalised vectors (numpy, one row per text)."""
    if not cands:
        return []
    vecs = encode([query] + [passage_text(h) for h in cands])
    sims = (vecs[1:] @ vecs[0]).astype(float)
    order = sorted(range(len(cands)), key=lambda i: (-sims[i], i))[:k]
    return [{**cands[i], "score": float(sims[i]), "bm25_score": cands[i].get("score"), "bm25_rank": i + 1}
            for i in order]


def _encode_fn(enc):
    return lambda texts: enc.encode(texts, batch_size=BATCH, normalize_embeddings=True,
                                    convert_to_numpy=True, show_progress_bar=False)


def load_cache(lang: str) -> dict[str, dict]:
    p = CACHE / f"{lang}.jsonl"
    out = {}
    if p.exists():
        for line in open(p, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                break  # truncated last line from a crash; recomputed on resume
            out[r["id"]] = r
    return out


def fill_cache(lang: str, rows: list[dict], n_candidates: int, k: int = 5, log=print) -> dict[str, dict]:
    """Compute and append reranked hits for rows not yet cached; returns {id: cache row}."""
    from src.retrieve import get_retriever

    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"{lang}.jsonl"
    cache = load_cache(lang)
    if p.exists():  # drop a partially written trailing line
        good = [json.dumps(r, ensure_ascii=False) for r in cache.values()]
        if len(good) != sum(1 for l in open(p, encoding="utf-8") if l.strip()):
            p.write_text("".join(g + "\n" for g in good), encoding="utf-8")
    stale = [i for i, r in cache.items() if r["n_candidates"] != n_candidates]
    if stale:
        raise RuntimeError(f"{p}: {len(stale)} rows cached with a different n_candidates; move the cache away")
    todo = [r for r in rows if r["id"] not in cache]
    log(f"rerank {lang}: {len(rows) - len(todo)} cached, {len(todo)} to do (BM25 top-{n_candidates} -> bge-m3 top-{k})")
    if not todo:
        return cache
    retr = get_retriever(lang)
    encode = _encode_fn(get_encoder())
    t_start = time.perf_counter()
    with open(p, "a", encoding="utf-8") as f:
        for i, row in enumerate(todo, 1):
            t0 = time.perf_counter()
            cands = retr.search(row["question"], k=n_candidates)
            t1 = time.perf_counter()
            hits = rerank(row["question"], cands, k, encode)
            t2 = time.perf_counter()
            rec = {"id": row["id"], "query": row["question"], "n_candidates": n_candidates, "hits": hits,
                   "bm25_latency_s": t1 - t0, "rerank_latency_s": t2 - t1}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            cache[row["id"]] = rec
            if i == 1 or i % 25 == 0 or i == len(todo):
                rate = (time.perf_counter() - t_start) / i
                log(f"rerank {lang}: {i}/{len(todo)}  {rate:.2f}s/q (last bm25 {t1 - t0:.2f}s, "
                    f"rerank {t2 - t1:.2f}s)  ETA {rate * (len(todo) - i) / 60:.1f} min")
    return cache
