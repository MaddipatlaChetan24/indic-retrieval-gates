"""Fakes for baseline tests: a scripted LM with the src.baselines._lm interface and a recording retriever."""
from __future__ import annotations

import math
import re

import numpy as np

from src.baselines._lm import Gen
from src.baselines._text import token_spans

_PIECE = re.compile(r"\s*\S+|\s+")


class FakeLM:
    """Word-piece tokenizer (each whitespace-prefixed word is one token).

    script(prompt_text) -> list of (piece, prob, entropy); generation stops at the script end
    (finished=True) or after max_tokens (finished=False).
    """

    def __init__(self, script, attention=None):
        self.script, self._attention = script, attention
        self.vocab, self.inv = {}, {}
        self.prompts, self.attn_calls = [], []

    def _id(self, piece):
        if piece not in self.vocab:
            self.vocab[piece] = len(self.vocab)
            self.inv[self.vocab[piece]] = piece
        return self.vocab[piece]

    def encode(self, text):
        return [self._id(p) for p in _PIECE.findall(text)]

    def decode(self, ids):
        return "".join(self.inv[i] for i in ids)

    def prompt(self, question, passages=None, prefix=""):
        ctx = ",".join(p["docid"] for p in passages) if passages else ""
        return f"Q:{question}|P:{ctx}|A:{prefix}"

    def generate(self, prompt_text, max_tokens=64):
        self.prompts.append(prompt_text)
        steps = self.script(prompt_text)
        finished = len(steps) <= max_tokens
        steps = steps[:max_tokens]
        ids = [self._id(p) for p, _, _ in steps]
        text, spans = token_spans(self.decode, ids)
        return Gen(text, ids, [math.log(p) for _, p, _ in steps], [e for _, _, e in steps], finished, spans)

    def attention(self, ids):
        self.attn_calls.append(list(ids))
        L = len(ids)
        if self._attention is not None:
            return self._attention(ids, self)
        w = np.tril(np.ones((L, L)))
        return np.stack([w / w.sum(1, keepdims=True)] * 2)


class FakeRetriever:
    def __init__(self, docid="d1"):
        self.queries, self.docid = [], docid

    def search(self, query, k=5):
        self.queries.append((query, k))
        return [{"docid": f"{self.docid}", "title": "Paris", "text": "Paris is the capital of France.", "score": 9.0}] + [
            {"docid": f"x{i}", "title": "other", "text": "unrelated", "score": 1.0} for i in range(k - 1)]


def toks(text, prob=0.95, ent=0.1, overrides=None):
    """Split text into word pieces with default prob/entropy; overrides: {piece.strip(): (prob, ent)}."""
    out = []
    for p in _PIECE.findall(text):
        pr, en = (overrides or {}).get(p.strip(), (prob, ent))
        out.append((p, pr, en))
    return out
