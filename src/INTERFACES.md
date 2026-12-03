# Shared interfaces (contract between agents — change only via the orchestrator)

Python: `.venv/bin/python` (3.11). Run modules from repo root: `python -m scripts.x` / `python -m src.x`.

## Data — owner: data-engineer
- `data/processed/{lang}.jsonl`: `id, question, question_en, answers (list[str]), lang, subset (native|parallel), split (train|cal|test), source`, optional `needs_native_check`.
- `src/loaders.py`
  - `load_lang(lang, split=None, subset=None, n=None, seed=13) -> list[dict]` (deterministic order; `n` takes a fixed stratified sample)
  - `normalize_answer(s: str) -> str` — THE single normaliser (NFC, lowercase, strip punctuation/articles where applicable). Every evaluator imports this.
- `src/retrieve.py`
  - `get_retriever(lang) -> Retriever`; `Retriever.search(query: str, k=5) -> list[{"docid","title","text","score"}]`
  - BM25 via Pyserini prebuilt MIRACL index for that language. Fixed for all methods.

## Generation — owner: experiment-runner (the ONLY code that loads models)
- `src/generate.py`
  - `MODELS = {"qwen2.5-7b": <mlx repo>, "llama3.1-8b": ..., "qwen2.5-1.5b": ...}`
  - `load_model(name) -> (model, tokenizer)`
  - `build_prompt(question: str, passages: list[dict] | None = None) -> list[chat messages]` — identical template across languages except the question text.
  - `generate(model, tok, messages, max_tokens=64, temperature=0.0, seed=13, hidden_layer=None, stop_fn=None) -> dict` with
    `answer, tokens, token_logprobs, token_entropy (full-distribution), latency_s, hidden (np.float16 | None)`
  - Baselines that need step-wise control (FLARE/DRAGIN) may use `generate_stepwise(...)` if experiment-runner adds it; ask via STATUS.md.
- Result rows `results/{model}/{lang}/{pass}.jsonl`: `id, lang, model, pass, question, answers (gold), answer, tokens, token_logprobs, token_entropy, latency_s, n_retrieval_calls, n_lm_calls, passages (docids, rag only)`. `hidden.npy` row order = closed_book.jsonl order. Robustness pass `rag_dense` (Qwen2.5-7B, cal+test gold-ok rows): same prompt, decoding and row schema as `rag`, passages = BM25 top-100 reranked by BAAI/bge-m3 (src/rerank.py; cache results/cache/bge_m3_rerank/{lang}.jsonl); extra fields `retriever`, `passage_bm25_ranks`; `passage_scores` are bge-m3 cosines. `config.yaml` written next to results.

## Queue — owner: experiment-runner
- `runs/queue.yaml` (schema in file header). Others append jobs only.
- `scripts/queue_run.py` takes `results/.gpu.lock` (filelock), runs jobs by priority, resumable by id, logs to `logs/{job}.log`.
- Baseline jobs: `pass: baseline:<name>` → `importlib("src.baselines.<name>").run(item, model, tok, retriever) -> dict(answer, n_retrieval_calls, n_lm_calls, latency_s, ...)`; rows go to `results/{model}/{lang}/baseline_<name>.jsonl`.

## Analysis — owner: analyst
- `src/evaluate.py` (token_f1, in_accuracy, exact_match, labels helps/hurts/wasted/useless), `src/signals.py`, `src/probe.py`, `src/gate.py`, `src/conformal.py`, `analysis/make_all.py`.
- Gate-style baselines that need no generation (single-estimator gates, LLM-independent features, global conformal threshold, classifier) live in `src/baselines/` but are evaluated offline from saved results by analysis code — no queue job needed.
