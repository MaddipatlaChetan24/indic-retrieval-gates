"""Generation for all model passes (the ONLY module that loads models).

API (see src/INTERFACES.md):
    MODELS, load_model(name), build_prompt(question, passages=None),
    generate(model, tok, messages, max_tokens=64, temperature=0.0, seed=13, hidden_layer=None, stop_fn=None)
    run_job(job, log) -- executes one queue job (called by scripts/queue_run.py).
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

MODELS = {
    "qwen2.5-7b": "mlx-community/Qwen2.5-7B-Instruct-4bit",
    "llama3.1-8b": "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit",
    "qwen2.5-1.5b": "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
    "qwen2.5-14b": "mlx-community/Qwen2.5-14B-Instruct-4bit",  # size-trend extension; hidden layer = num_layers//2
}

# ---- prompt (identical across languages; only the question text / passages change) ----
SYSTEM = (
    "You are a question answering assistant. Reply with only the short answer "
    "(a name, number, date or short phrase), with no explanation. "
    "Answer in the same language as the question. If you are unsure, give your best guess."
)
RAG_INTRO = "Use the passages below if they help."
PASSAGE_MAX_CHARS = 1000
DEFAULT_MAX_TOKENS = 64
N_CONSISTENCY = 5
T_CONSISTENCY = 0.7
SEED = 13
RERANK_CANDIDATES = 100  # rag_dense: BM25 candidates reranked by bge-m3 (job field rerank_candidates)


def build_prompt(question: str, passages: list[dict] | None = None) -> list[dict]:
    if passages is None:
        user = f"Question: {question.strip()}\nAnswer:"
    else:
        ctx = "\n\n".join(
            f"[{i}] {p.get('title', '')}\n{(p.get('text') or '')[:PASSAGE_MAX_CHARS]}".strip()
            for i, p in enumerate(passages, 1)
        )
        user = f"{RAG_INTRO}\n\nPassages:\n{ctx}\n\nQuestion: {question.strip()}\nAnswer:"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def prompt_hash() -> str:
    spec = json.dumps([SYSTEM, RAG_INTRO, PASSAGE_MAX_CHARS, build_prompt("Q"), build_prompt("Q", [{"title": "T", "text": "X"}])])
    return hashlib.sha256(spec.encode()).hexdigest()[:12]


# ---- model ----
def load_model(name: str):
    from mlx_lm import load

    return load(MODELS.get(name, name))


def _layers(model):
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "layers"):
        return inner.layers
    if hasattr(model, "layers"):
        return model.layers
    raise AttributeError("cannot find transformer layers on model")


def middle_layer(model) -> int:
    return len(_layers(model)) // 2


def newline_stop(text: str) -> bool:
    """Stop once a non-empty first line is complete."""
    return "\n" in text.lstrip()


def generate(model, tok, messages, max_tokens=DEFAULT_MAX_TOKENS, temperature=0.0, seed=SEED,
             hidden_layer=None, stop_fn=None) -> dict:
    """Single-sequence decode with full-vocab logits at each step.

    hidden: output of transformer layer `hidden_layer` (0-based index) at the last prompt token,
    float16 numpy vector, or None.
    """
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    t0 = time.perf_counter()
    prompt = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
    if isinstance(prompt, dict):  # some tokenizers return BatchEncoding
        prompt = prompt["input_ids"]
    cache = make_prompt_cache(model)
    eos = set(getattr(tok, "eos_token_ids", None) or [tok.eos_token_id])
    if temperature > 0:
        mx.random.seed(seed)

    captured = {}
    layers = _layers(model)
    if hidden_layer is not None:
        orig = layers[hidden_layer]

        class _Hook:  # forwards attributes (e.g. llama's layer.use_sliding) to the wrapped layer
            def __call__(self, *a, **k):
                out = orig(*a, **k)
                captured["h"] = out[0, -1]
                return out

            def __getattr__(self, name):
                return getattr(orig, name)

        layers[hidden_layer] = _Hook()
    try:
        logits = model(mx.array(prompt)[None], cache=cache)[:, -1, :]
    finally:
        if hidden_layer is not None:
            layers[hidden_layer] = orig
    hidden = None
    if hidden_layer is not None:
        hidden = np.array(captured["h"].astype(mx.float32)).astype(np.float16)

    ids, lps, ents = [], [], []
    for _ in range(max_tokens):
        logits = logits.astype(mx.float32)
        logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        ent = -(mx.exp(logp) * logp).sum(axis=-1)
        if temperature > 0:
            nxt = mx.random.categorical(logits / temperature, axis=-1)
        else:
            nxt = mx.argmax(logits, axis=-1)
        lp = mx.take_along_axis(logp, nxt[:, None], axis=-1)
        mx.eval(nxt, lp, ent)
        t = int(nxt.item())
        if t in eos:
            break
        ids.append(t)
        lps.append(float(lp.item()))
        ents.append(float(ent.item()))
        if stop_fn is not None and stop_fn(tok.decode(ids)):
            break
        logits = model(nxt[:, None], cache=cache)[:, -1, :]

    answer = tok.decode(ids).strip()
    return {
        "answer": answer,
        "tokens": [tok.decode([i]) for i in ids],
        "token_ids": ids,
        "token_logprobs": lps,
        "token_entropy": ents,
        "latency_s": time.perf_counter() - t0,
        "n_prompt_tokens": len(prompt),
        "hidden": hidden,
    }


# ---- job execution (called by scripts/queue_run.py) ----
def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _done_ids(path: Path) -> list[str]:
    if not path.exists():
        return []
    ids = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    ids.append(json.loads(line)["id"])
                except (json.JSONDecodeError, KeyError):
                    break  # truncated last line from a crash: ignored, rewritten below
    return ids


def _repair_jsonl(path: Path, n_good: int):
    """Drop any partially written trailing line."""
    if not path.exists():
        return
    lines = [l for l in path.read_text().splitlines() if l.strip()]
    if len(lines) != n_good:
        path.write_text("".join(l + "\n" for l in lines[:n_good]))


def gen_config(job: dict, model, hidden_layer) -> dict:
    import mlx.core as mx
    import mlx_lm

    return {
        "job_id": job["id"], "model": job["model"], "model_repo": MODELS.get(job["model"], job["model"]),
        "lang": job["lang"], "pass": job["pass"], "n": job.get("n"), "split": job.get("split", "all"),
        "subset": job.get("subset", "all"),
        "max_tokens": job.get("max_tokens", DEFAULT_MAX_TOKENS),
        "temperature": T_CONSISTENCY if job["pass"] == "consistency" else 0.0,
        "n_samples": N_CONSISTENCY if job["pass"] == "consistency" else 1,
        "seed": SEED, "hidden_layer": hidden_layer, "n_layers": len(_layers(model)),
        "stop": "eos or first complete non-empty line",
        "prompt_hash": prompt_hash(), "system_prompt": SYSTEM, "rag_intro": RAG_INTRO,
        "passage_max_chars": PASSAGE_MAX_CHARS, "rag_k": 5,
        "mlx": mx.__version__, "mlx_lm": mlx_lm.__version__, "machine": platform.platform(),
        **(_dense_config(job) if job["pass"] == "rag_dense" else {}),
        **({"retriever": "bm25", "retrieval_index": "miracl-v1.0-en", "retrieval_query": "question_en"}
           if job["pass"] == "rag_xret" else {}),
    }


def _dense_config(job: dict) -> dict:
    from src import rerank

    return {"retriever": "bm25+bge-m3", "rerank_model": rerank.MODEL,
            "rerank_candidates": job.get("rerank_candidates", RERANK_CANDIDATES),
            "rerank_max_seq_len": rerank.MAX_SEQ_LEN, "rerank_query": "question (own language)",
            "rerank_passage": "title + newline + text", "rerank_score": "cosine (normalised dense CLS)",
            "rerank_cache": f"results/cache/bge_m3_rerank/{job['lang']}.jsonl"}


def _write_config(out_dir: Path, key: str, cfg: dict):
    path = out_dir / "config.yaml"
    allcfg = yaml.safe_load(path.read_text()) if path.exists() else {}
    allcfg = allcfg or {}
    prev = allcfg.get(key)
    check = ("prompt_hash", "model_repo", "max_tokens", "temperature", "seed", "hidden_layer", "n_samples")
    if prev and any(prev.get(k) != cfg.get(k) for k in check):
        diff = {k: (prev.get(k), cfg.get(k)) for k in check if prev.get(k) != cfg.get(k)}
        raise RuntimeError(f"{path}:{key} was produced with different settings {diff}; "
                           f"move the old results away before resuming")
    runs = (prev or {}).get("runs", [])
    runs.append({"job_id": cfg["job_id"], "started": _now()})
    allcfg[key] = {**cfg, "runs": runs}
    path.write_text(yaml.safe_dump(allcfg, sort_keys=False, allow_unicode=True))


def _hidden_finalize(bin_path: Path, npy_path: Path, n_rows: int, dim: int):
    """hidden.npy row i == closed_book.jsonl line i (bin rows are appended in lockstep and truncated
    to the jsonl row count on resume)."""
    if not bin_path.exists():
        return
    raw = np.fromfile(bin_path, dtype=np.float16)
    if dim <= 0 or raw.size != n_rows * dim:
        raise RuntimeError(f"{bin_path}: {raw.size} values != {n_rows} jsonl rows x dim {dim}")
    arr = raw.reshape(n_rows, dim)
    np.save(npy_path, arr)


def sample_by_id(rows: list[dict], n: int, seed: int = SEED) -> list[dict]:
    """n rows chosen by sha256(seed:parallel_id or id) rank within each subset (proportional, largest remainder),
    independent of file order or other fields. Returned sorted by id."""
    if n >= len(rows):
        return sorted(rows, key=lambda r: r["id"])
    rank = lambda r: hashlib.sha256(f"{seed}:{r.get('parallel_id') or r['id']}".encode()).hexdigest()
    strata: dict[str, list[dict]] = {}
    for r in rows:
        strata.setdefault(r.get("subset", "all"), []).append(r)
    keys = sorted(strata)
    quotas = {k: n * len(strata[k]) / len(rows) for k in keys}
    alloc = {k: int(quotas[k]) for k in keys}
    for k in sorted(keys, key=lambda k: (-(quotas[k] - alloc[k]), k))[: n - sum(alloc.values())]:
        alloc[k] += 1
    keep = [r for k in keys for r in sorted(strata[k], key=rank)[: alloc[k]]]
    return sorted(keep, key=lambda r: r["id"])


def select_items(job: dict) -> list[dict]:
    """Rows for a job: split may be one split or comma-separated ("cal,test"); n / sample as documented;
    gold_filter: ok keeps gold_flag ok + unreviewed native rows (as the analysis gold filter)."""
    from src.loaders import load_lang

    lang = job["lang"]
    split = job.get("split", "all")
    subset = job.get("subset", "all")
    if split not in (None, "all") and "," in split:  # several splits, e.g. "cal,test" (file order)
        keep = set(split.split(","))
        items = [r for r in load_lang(lang, subset=None if subset in (None, "all") else subset)
                 if r["split"] in keep]
        if job.get("n"):
            items = sample_by_id(items, job["n"], SEED)
    elif job.get("sample") == "id_hash" and job.get("n"):
        items = sample_by_id(load_lang(lang, split=None if split in (None, "all") else split,
                                       subset=None if subset in (None, "all") else subset), job["n"], SEED)
    else:
        items = load_lang(lang, split=None if split in (None, "all") else split,
                          subset=None if subset in (None, "all") else subset, n=job.get("n"), seed=SEED)
    if job.get("gold_filter") == "ok":  # same rule as analysis/load.py (DECISIONS #6)
        items = [r for r in items if r.get("gold_flag") in (None, "ok")
                 or (r.get("subset") == "native" and r.get("gold_flag") == "unreviewed")]
    return items


def run_job(job: dict, log, model=None, tok=None) -> dict:
    """Run one queue job. Returns {'n_done','n_new','sec_per_q'}."""
    p = job["pass"]
    lang = job["lang"]
    root = Path(job.get("results_root", "results"))
    out_dir = root / job["model"] / lang
    out_dir.mkdir(parents=True, exist_ok=True)
    # out_name: optional file stem (e.g. rag_xret_native) so a new row set does not append to an existing file
    fname = (job.get("out_name") or p.replace("baseline:", "baseline_")) + ".jsonl"
    out = out_dir / fname

    items = select_items(job)
    done = _done_ids(out)
    _repair_jsonl(out, len(done))
    done_set = set(done)
    todo = [it for it in items if it["id"] not in done_set]
    log(f"{job['id']}: {len(items)} items, {len(items) - len(todo)} already done, {len(todo)} to run -> {out}")
    if not todo:
        if p == "closed_book":
            _hidden_finalize(out_dir / "hidden.f16.bin", out_dir / "hidden.npy", len(done), _hidden_dim(out_dir))
        return {"n_done": len(items), "n_new": 0, "sec_per_q": None}

    if model is None:
        model, tok = load_model(job["model"])
    baseline = importlib.import_module(f"src.baselines.{p.split(':', 1)[1]}") if p.startswith("baseline:") else None
    retriever = None
    if p in ("rag", "rag_xret") or baseline is not None:
        from src.retrieve import LOCAL, PREBUILT, get_retriever

        # rag_xret: English MIRACL index for every language (query = question_en), so parallel rows
        # share identical passages across languages
        ret_lang = "en" if p == "rag_xret" else lang
        # never let a queue job trigger Pyserini's prebuilt-index download (en is 17.7 GB)
        local = LOCAL / PREBUILT.get(ret_lang, f"miracl-v1.0-{ret_lang}")
        if not local.exists():
            raise RuntimeError(f"local BM25 index {local} missing; refusing prebuilt download")
        retriever = get_retriever(ret_lang)
    hl = middle_layer(model) if p == "closed_book" else None
    cfg = gen_config(job, model, hl)
    _write_config(out_dir, fname[:-6], cfg)
    max_tokens = cfg["max_tokens"]
    dense = None
    if p == "rag_dense":  # BM25 top-N reranked by bge-m3; cached before generation (timed separately)
        from src.rerank import fill_cache

        dense = fill_cache(lang, todo, cfg["rerank_candidates"], k=5, log=log)

    bin_path = out_dir / "hidden.f16.bin"
    n_rows = len(done)
    if p == "closed_book" and bin_path.exists():  # keep bin rows aligned with jsonl rows
        dim = _hidden_dim(out_dir)
        with bin_path.open("r+b") as f:
            f.truncate(n_rows * dim * 2)

    t_start = time.perf_counter()
    with out.open("a") as fout:
        for i, it in enumerate(todo, 1):
            base = {"id": it["id"], "lang": lang, "model": job["model"], "pass": p,
                    "question": it["question"], "answers": it["answers"]}
            if baseline is not None:
                t0 = time.perf_counter()
                res = baseline.run(it, model, tok, retriever)
                res.setdefault("latency_s", time.perf_counter() - t0)
                row = {**base, **res}
            elif p == "consistency":
                msgs = build_prompt(it["question"])
                samples = []
                for s in range(N_CONSISTENCY):
                    g = generate(model, tok, msgs, max_tokens, T_CONSISTENCY, SEED + s, stop_fn=newline_stop)
                    g.pop("hidden")
                    samples.append(g)
                row = {**base, "answer": samples[0]["answer"], "samples": samples,
                       "latency_s": sum(s["latency_s"] for s in samples),
                       "n_retrieval_calls": 0, "n_lm_calls": N_CONSISTENCY}
            else:
                passages = None
                q = it["question"]
                if p == "translated":
                    q = it["question_en"]
                    base["question_en"] = q
                elif p == "rag":
                    t0 = time.perf_counter()
                    passages = retriever.search(it["question"], k=5)
                    t_ret = time.perf_counter() - t0
                elif p == "rag_xret":
                    base["question_en"] = it["question_en"]
                    t0 = time.perf_counter()
                    passages = retriever.search(it["question_en"], k=5)
                    t_ret = time.perf_counter() - t0
                elif p == "rag_dense":
                    c = dense[it["id"]]
                    passages = c["hits"]
                    t_ret = c["bm25_latency_s"] + c["rerank_latency_s"]
                g = generate(model, tok, build_prompt(q, passages), max_tokens, 0.0, SEED,
                             hidden_layer=hl, stop_fn=newline_stop)
                h = g.pop("hidden")
                row = {**base, **g, "n_retrieval_calls": int(passages is not None), "n_lm_calls": 1}
                if passages is not None:
                    row["passages"] = [d["docid"] for d in passages]
                    row["passage_scores"] = [d.get("score") for d in passages]
                    row["passage_titles"] = [d.get("title", "") for d in passages]
                    row["passage_texts"] = [(d.get("text") or "")[:PASSAGE_MAX_CHARS] for d in passages]
                    row["retrieval_latency_s"] = t_ret
                    if p == "rag_xret":
                        row["retriever"] = "bm25-en(question_en)"
                    if p == "rag_dense":
                        row["retriever"] = "bm25+bge-m3"
                        row["passage_bm25_ranks"] = [d["bm25_rank"] for d in passages]
                if h is not None:
                    with bin_path.open("ab") as fb:
                        fb.write(h.astype(np.float16).tobytes())
                    _hidden_dim(out_dir, len(h))
                    if i == 1:
                        log(f"hidden: layer {hl} of {cfg['n_layers']}, shape {h.shape}, dtype {h.dtype}")
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()
            n_rows += 1
            if i == 1 or i % 10 == 0 or i == len(todo):
                el = time.perf_counter() - t_start
                rate = el / i
                log(f"{job['id']}: {len(done) + i}/{len(items)}  {rate:.2f}s/q  "
                    f"ETA {rate * (len(todo) - i) / 60:.1f} min  last={row.get('answer', '')[:60]!r}")
    if p == "closed_book":
        _hidden_finalize(bin_path, out_dir / "hidden.npy", n_rows, _hidden_dim(out_dir))
    sec = (time.perf_counter() - t_start) / len(todo)
    return {"n_done": len(items), "n_new": len(todo), "sec_per_q": sec}


def _hidden_dim(out_dir: Path, dim: int | None = None) -> int:
    p = out_dir / "hidden_dim.txt"
    if dim is not None:
        if not p.exists():
            p.write_text(str(dim))
        return dim
    return int(p.read_text()) if p.exists() else 0
