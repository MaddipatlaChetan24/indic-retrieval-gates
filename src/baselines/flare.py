"""FLARE-direct (Jiang et al., 2023, "Active Retrieval Augmented Generation"), adapted to MLX + BM25.

Follows the official implementation (github.com/jzbjyb/FLARE, configs/2wikihop_flare_config.json):
  - look ahead: generate the next sentence (up to the remaining token budget, truncated at the first
    sentence boundary, min_sent_len=5 chars);
  - trigger: retrieve iff ANY token of that sentence has probability <= theta (look_ahead_filter_prob=0.8);
  - query: masked look-ahead, tokens with probability <= beta (look_ahead_mask_prob=0.4) blanked
    ("simple" masking), prefixed by the question (official option only_use_look_ahead=False);
  - on retrieval, regenerate the sentence with the retrieved passages; passages persist for later
    steps until replaced (ctx_increase="replace"); stop at end of answer or 64 generated tokens.
Deviations (pre-retrieval off, k=5, shared prompt, ...) are listed in src/baselines/NOTES.md.

Queue: pass "baseline:flare" -> run(item, model, tok, retriever).
"""
from __future__ import annotations

import math
import time

from src.baselines._text import join_text, sentence_spans

DEFAULTS = dict(
    theta=0.8,             # look_ahead_filter_prob
    beta=0.4,              # look_ahead_mask_prob
    k=5,                   # passages per retrieval (project-wide top-5; official 2)
    max_tokens=64,         # generate_max_length / max_generation_len budget
    max_query_tokens=64,   # max_query_length (left-truncated, keeps the end)
    min_sent_len=5,        # FLARE CtxPrompt.min_sent_len
    pre_retrieval=False,   # official config: look_ahead_pre_retrieval="first" (see NOTES.md)
    max_steps=10,
)


def _first_sentence(gen, min_sent_len):
    """(sentence text, n tokens in it, generation ends with this sentence)."""
    text = gen.text
    sp = sentence_spans(text, min_sent_len)
    if not sp:
        return "", len(gen.ids), gen.finished
    end = sp[0][1]
    n = sum(1 for s, _ in gen.spans if s < end) if gen.spans else len(gen.ids)
    rest = text[end:].strip()
    return text[sp[0][0]:end], n, gen.finished and not rest


def _masked_query(gen, n, beta):
    """FLARE 'simple' masking: keep tokens with p > beta, replace the others by a space."""
    pieces = []
    for (s, e), lp in zip(gen.spans[:n], gen.logprobs[:n]):
        pieces.append(gen.text[s:e] if math.exp(lp) > beta else " ")
    return " ".join("".join(pieces).split())


def truncate_query(lm, query, max_tokens):
    """Keep the last `max_tokens` tokens (left truncation, as in both originals). A byte-level BPE cut can
    land inside a multi-byte Indic character; the dangling partial character (U+FFFD) is dropped."""
    ids = lm.encode(query)
    if len(ids) <= max_tokens:
        return query
    return lm.decode(ids[-max_tokens:]).lstrip("�").strip()


def run(item, model, tok, retriever, lm=None, **cfg) -> dict:
    c = {**DEFAULTS, **cfg}
    if lm is None:
        from src.baselines._lm import MLXLM

        lm = MLXLM(model, tok)
    t0 = time.perf_counter()
    q = item["question"]
    text, docs = "", None
    n_ret = n_lm = 0
    queries, retrieved, triggers = [], [], []

    def retrieve(query):
        nonlocal n_ret
        query = truncate_query(lm, query, c["max_query_tokens"])
        hits = retriever.search(query, k=c["k"])
        n_ret += 1
        queries.append(query)
        retrieved.append([h["docid"] for h in hits])
        return hits

    if c["pre_retrieval"]:
        docs = retrieve(q)

    for _ in range(c["max_steps"]):
        budget = c["max_tokens"] - (len(lm.encode(text)) if text else 0)
        if budget <= 0:
            break
        g = lm.generate(lm.prompt(q, docs, prefix=text), budget)
        n_lm += 1
        sent, n, done = _first_sentence(g, c["min_sent_len"])
        if not sent:
            break
        low = [lp for lp in g.logprobs[:n] if math.exp(lp) <= c["theta"]]
        triggers.append(bool(low))
        if low:
            docs = retrieve(join_text(q, _masked_query(g, n, c["beta"])))
            g = lm.generate(lm.prompt(q, docs, prefix=text), budget)
            n_lm += 1
            sent, n, done = _first_sentence(g, c["min_sent_len"])
            if not sent:
                break
        text = join_text(text, sent)
        if done:
            break

    return {
        "answer": text.strip(),
        "n_retrieval_calls": n_ret,
        "n_lm_calls": n_lm,
        "latency_s": time.perf_counter() - t0,
        "retrieval_queries": queries,
        "retrieved_docids": retrieved,
        "triggers": triggers,
        "baseline_config": {k: c[k] for k in DEFAULTS},
    }
