"""DRAGIN (Su et al., 2024, "Dynamic Retrieval Augmented Generation based on the Information Needs of
LLMs"), adapted to MLX + BM25. Follows github.com/oneal2000/DRAGIN src/generate.py (AttnWeightRAG,
method="dragin") with config Llama2-7b-chat/2WikiMultihopQA/DRAGIN.json:
  hallucination_threshold=1.0, query_formulation="real_words", retrieve_keep_top_k=25,
  check_real_words=true, generate_max_length=64, attention solver "max".

RIND (trigger): per word w of a new sentence, s(w) = a(w)/sum_sent(a) * H(w) * |sent|, where
  a(w) = max over later positions of last-layer attention to w's tokens, averaged over heads, summed over
  w's tokens (computed on the generated tokens alone, as in the original), H(w) = mean full-distribution
  entropy of w's tokens. Retrieve iff some s(w) > threshold in the first sentence that has one.
QFS (query): attention of the hallucinated words over all preceding text (question + generated text),
  keep the top-25 content words in original order.
After retrieval, regenerate from the truncation point with passages and keep the first sentence.
Deviations (sentence/POS handling, k=5, shared prompt, stop rule) are in src/baselines/NOTES.md.

Queue: pass "baseline:dragin" -> run(item, model, tok, retriever).
"""
from __future__ import annotations

import time

import numpy as np

from src.baselines._text import (first_sentence, group_words, is_real_word, join_text, sentence_spans,
                                 token_spans, word_span)
from src.baselines.flare import truncate_query

DEFAULTS = dict(
    threshold=1.0,         # hallucination_threshold
    keep_top_k=25,         # retrieve_keep_top_k
    check_real_words=True,
    k=5,                   # passages per retrieval (project-wide top-5; official retrieve_topk=3)
    max_tokens=64,         # generate_max_length
    max_query_tokens=64,   # BM25.retrieve max_query_length (left-truncated)
    max_steps=10,
)


def _words(text, spans):
    groups = group_words(text, spans)
    return groups, [text[slice(*word_span(spans, w))].strip() for w in groups]


def detect(gen, attn, lang, threshold, check_real_words=True):
    """RIND on one generation. attn: [H, L, L] last-layer weights over gen.ids.
    Returns (hallucinated, prev_text, curr_words, curr_hits)."""
    text, spans = gen.text, gen.spans
    groups, words = _words(text, spans)
    tok_att = attn.max(axis=1).mean(axis=0)  # solver "max": max over query rows, mean over heads
    ent = np.asarray(gen.entropy, dtype=float)
    w_att = np.array([tok_att[w].sum() for w in groups])
    w_ent = np.array([ent[w].mean() for w in groups])
    sents = sentence_spans(text)
    starts = []  # char offset of each word's first non-space char
    for w in groups:
        s, e = word_span(spans, w)
        starts.append(s + len(text[s:e]) - len(text[s:e].lstrip()))
    for sid, (ss, se) in enumerate(sents):
        idx = [i for i, st in enumerate(starts) if ss <= st < se and words[i]]
        if not idx:
            continue
        a = w_att[idx]
        a = a / a.sum() if a.sum() > 0 else np.full(len(idx), 1.0 / len(idx))
        value = a * w_ent[idx] * len(idx)
        hits = (value > threshold).astype(int)
        if hits.any():
            if check_real_words:
                filt = np.array([int(h and is_real_word(words[i], lang)) for h, i in zip(hits, idx)])
                if filt.any():  # original would divide by zero if no content word remains
                    hits = filt
            prev = text[:ss].strip() if sid else ""
            return True, prev, [words[i] for i in idx], hits.tolist()
    return False, text, None, None


def real_words_query(lm, prev_text, curr_words, curr_hits, lang, keep_top_k):
    """DRAGIN keep_real_words: attention (head-averaged, last layer) from the hallucinated words to all
    preceding words; keep the top-k content words, in original order."""
    all_text = join_text(prev_text, " ".join(curr_words))
    ids = lm.encode(all_text)
    text, spans = token_spans(lm.decode, ids)
    groups, words = _words(text, spans)
    att = lm.attention(ids).mean(axis=0)  # [L, L]
    L = len(ids)
    per_word = []
    for w in groups:
        acc = np.zeros(L)
        r0 = w[0]
        for i in w:
            if i == 0 or r0 == 0:
                continue
            v = att[i - 1, :r0]
            if v.sum() > 0:
                acc[:r0] += v / v.sum()
        acc /= len(w)
        per_word.append(np.array([acc[g].sum() for g in groups]))
    curr_st = len(groups) - len(curr_words)
    hit_rows = [per_word[curr_st + j] for j, h in enumerate(curr_hits) if h and 0 <= curr_st + j < len(groups)]
    fwd = np.mean(hit_rows, axis=0) if hit_rows else np.zeros(len(groups))
    pairs = []
    for i, w in enumerate(words):
        if i >= curr_st and 0 <= i - curr_st < len(curr_hits) and curr_hits[i - curr_st]:
            continue
        if is_real_word(w, lang):
            pairs.append((fwd[i], w, i))
    pairs = sorted(pairs, key=lambda x: -x[0])[: min(keep_top_k, len(pairs))]
    return " ".join(w for _, w, _ in sorted(pairs, key=lambda x: x[2]))


def run(item, model, tok, retriever, lm=None, **cfg) -> dict:
    c = {**DEFAULTS, **cfg}
    if lm is None:
        from src.baselines._lm import MLXLM

        lm = MLXLM(model, tok)
    t0 = time.perf_counter()
    q, lang = item["question"], item.get("lang", "en")
    text = ""
    n_ret = n_lm = n_attn = 0
    queries, retrieved, triggers = [], [], []

    for _ in range(c["max_steps"]):
        old_len = len(text)
        g = lm.generate(lm.prompt(q, None, prefix=text), c["max_tokens"])
        n_lm += 1
        if not g.text.strip():
            break
        attn = lm.attention(g.ids)
        n_attn += 1
        hall, ptext, curr_words, curr_hits = detect(g, attn, lang, c["threshold"], c["check_real_words"])
        triggers.append(bool(hall))
        if not hall:
            text = join_text(text, g.text)
            if g.finished:
                break
        else:
            query = real_words_query(lm, join_text(q, text, ptext), curr_words, curr_hits, lang, c["keep_top_k"])
            n_attn += 1
            query = truncate_query(lm, query or join_text(q, text, ptext), c["max_query_tokens"])
            hits = retriever.search(query, k=c["k"])
            n_ret += 1
            queries.append(query)
            retrieved.append([h["docid"] for h in hits])
            prefix = join_text(text, ptext)
            g2 = lm.generate(lm.prompt(q, hits, prefix=prefix), c["max_tokens"])
            n_lm += 1
            new = first_sentence(g2.text)
            text = join_text(text, ptext, new)
            if g2.finished and new.strip() == g2.text.strip():
                break
        if len(lm.encode(text)) > c["max_tokens"] or len(text) <= old_len or "the answer is" in text:
            break

    return {
        "answer": text.strip(),
        "n_retrieval_calls": n_ret,
        "n_lm_calls": n_lm,
        "n_attention_passes": n_attn,
        "latency_s": time.perf_counter() - t0,
        "retrieval_queries": queries,
        "retrieved_docids": retrieved,
        "triggers": triggers,
        "baseline_config": {k: c[k] for k in DEFAULTS},
    }
