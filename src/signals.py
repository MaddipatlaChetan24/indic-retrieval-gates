"""Cheap retrieval-gate signals computed offline from saved result rows.

Orientation convention: every `s_*` score is oriented so that HIGHER = more reason to retrieve.
Orientation is fixed a priori (not flipped per language), so a signal that inverts in a language shows AUC < 0.5.
"""
from __future__ import annotations

import math
import re

import numpy as np

from src.evaluate import in_accuracy, string_agreement

QTYPES = ("who", "when", "where", "which", "how_many", "how", "why", "what", "other")
_QTYPE_RE = [
    ("how_many", re.compile(r"\bhow (many|much)\b")),
    ("who", re.compile(r"\b(who|whom|whose)\b")),
    ("when", re.compile(r"\b(when|what year|which year)\b")),
    ("where", re.compile(r"\bwhere\b")),
    ("which", re.compile(r"\bwhich\b")),
    ("why", re.compile(r"\bwhy\b")),
    ("how", re.compile(r"\bhow\b")),
    ("what", re.compile(r"\bwhat\b")),
]


def logit_signals(row: dict) -> dict:
    """mean/max full-distribution token entropy and perplexity of the greedy answer."""
    ent = np.asarray(row.get("token_entropy") or [], dtype=float)
    lp = np.asarray(row.get("token_logprobs") or [], dtype=float)
    return {
        "mean_entropy": float(ent.mean()) if ent.size else math.nan,
        "max_entropy": float(ent.max()) if ent.size else math.nan,
        "perplexity": float(np.exp(-lp.mean())) if lp.size else math.nan,
        "answer_len": float(len(row.get("tokens") or [])),
    }


def question_type(question_en: str) -> str:
    q = (question_en or "").lower()
    for name, rx in _QTYPE_RE:
        if rx.search(q):
            return name
    return "other"


ENTITY_COLS = ("entity_coverage", "entity_coverage_title", "bm25_top1", "bm25_gap")


def entity_coverage_features(question: str, lang: str, hits: list[dict] | None) -> dict:
    """BM25 proxy for entity coverage in that language's Wikipedia: the definition in
    src/baselines/llm_independent.coverage_features (reused, not duplicated). NaN without cached hits."""
    from src.baselines.llm_independent import coverage_features
    f = coverage_features(question, lang, hits)
    return dict(zip(ENTITY_COLS, (f["cov_text"], f["cov_title"], f["bm25_top1"], f["bm25_gap"])))


def question_features(question: str, question_en: str, lang: str = "", hits: list[dict] | None = None) -> dict:
    out = {"q_len": float(len((question or "").split()))}
    qt = question_type(question_en or question)
    out.update({f"qtype_{t}": float(qt == t) for t in QTYPES})
    out.update(entity_coverage_features(question, lang, hits))
    return out


def robust_match(a: str, b: str) -> bool:
    """Script-robust string match in either direction (containment at token boundaries)."""
    if not (a or "").strip() or not (b or "").strip():
        return False
    return bool(in_accuracy(a, [b]) or in_accuracy(b, [a]))


def xling_disagreement(answer: str, answer_from_en: str) -> float:
    """String-only cross-lingual disagreement: 1 - robust_match(native answer, English-question answer).
    NaN if the translated pass is missing. make_all replaces non-matches by 1 - cosine (DECISIONS.md #7)."""
    if answer_from_en is None or (isinstance(answer_from_en, float) and math.isnan(answer_from_en)):
        return math.nan
    return 0.0 if robust_match(answer, answer_from_en) else 1.0


class TextEncoder:
    """Multilingual sentence encoder (CPU, no LLM) with an on-disk cache of normalised vectors."""

    def __init__(self, model_name: str, cache_path=None):
        self.model_name, self.cache_path, self._enc, self.cache = model_name, cache_path, None, {}
        if cache_path is not None:
            from pathlib import Path
            p = Path(cache_path)
            if p.exists():
                z = np.load(p, allow_pickle=False)
                self.cache = dict(zip(z["texts"].tolist(), z["vecs"]))

    def encode(self, texts: list[str]) -> np.ndarray:
        todo = sorted({t for t in texts if t not in self.cache})
        if todo:
            if self._enc is None:
                import os
                os.environ.setdefault("HF_HUB_OFFLINE", "1")  # model is cached locally
                from sentence_transformers import SentenceTransformer
                self._enc = SentenceTransformer(self.model_name, device="cpu")
            vecs = self._enc.encode(todo, batch_size=64, normalize_embeddings=True)
            self.cache.update(zip(todo, np.asarray(vecs, np.float32)))
            if self.cache_path is not None:
                from pathlib import Path
                Path(self.cache_path).parent.mkdir(parents=True, exist_ok=True)
                keys = list(self.cache)
                np.savez(self.cache_path, texts=np.array(keys), vecs=np.stack([self.cache[k] for k in keys]))
        return np.stack([self.cache[t] for t in texts]) if texts else np.zeros((0, 1))

    def sim(self, a: list[str], b: list[str]) -> np.ndarray:
        return np.sum(self.encode([x or "" for x in a]) * self.encode([x or "" for x in b]), axis=1)


def consistency_signals(samples: list[str]) -> dict:
    """Lexical inconsistency and EigValLaplacian-style score over sampled answers (reference upper bound)."""
    k = len(samples)
    if k < 2:
        return {"lex_inconsistency": math.nan, "eigval_laplacian": math.nan}
    S = np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            S[i, j] = S[j, i] = string_agreement(samples[i], samples[j])
    off = S[~np.eye(k, dtype=bool)]
    d = S.sum(1)
    L = np.eye(k) - S / np.sqrt(np.outer(d, d))
    lam = np.linalg.eigvalsh(L)
    return {"lex_inconsistency": float(1 - off.mean()), "eigval_laplacian": float(np.clip(1 - lam, 0, None).sum())}


# a-priori orientation: score = sign * raw  (higher = retrieve)
SIGNAL_ORIENTATION = {
    "mean_entropy": 1, "max_entropy": 1, "perplexity": 1,
    "probe_en": 1, "xling_disagree": 1,
    "lex_inconsistency": 1, "eigval_laplacian": 1,
}
