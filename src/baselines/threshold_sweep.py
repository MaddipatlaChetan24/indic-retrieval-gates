"""Threshold sweep for FLARE / DRAGIN in ONE GPU pass per (model, lang, method).

Runs the unchanged flare.run / dragin.run once per threshold of a fixed grid, but through a memoising
wrapper around the LM and the retriever. Greedy decoding and BM25 are deterministic, so two thresholds that
take the same path share every call: the GPU only pays for the distinct generations (typically the
closed-book look-ahead plus one retrieval-conditioned regeneration per distinct firing point). Every grid
threshold is therefore evaluated EXACTLY (same code path as a separate run with that threshold), not
approximated. Per-threshold counters (n_lm_calls, n_retrieval_calls) are those reported by run() itself;
per-threshold latency is "attributed": the sum of the measured wall time of every LM / attention / retrieval
call that threshold's run used (cached or not), i.e. what a standalone run would have spent on model and
retriever calls (Python overhead excluded).

Queue: pass "baseline:flare_sweep" / "baseline:dragin_sweep" with out_name tune_flare / tune_dragin (NOT
baseline_*, so analysis/make_all.py does not mistake the sweep file for a default-threshold baseline).
Offline evaluation: src/baselines/tune_thresholds.py.
"""
from __future__ import annotations

import time

FLARE_GRID = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0]
# 1e9 = never fires (RIND values are bounded by |sentence| * ln|V|); 0.0 fires on any positive RIND value
DRAGIN_GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 1e9]


class _Ledger:
    def __init__(self):
        self.spent = 0.0


class CachedLM:
    """Same interface as src.baselines._lm.MLXLM; generate/attention memoised on their exact inputs."""

    def __init__(self, lm, ledger):
        self.lm, self.ledger = lm, ledger
        self._gen, self._att = {}, {}
        self.n_real_generate = self.n_real_attention = 0

    def prompt(self, question, passages=None, prefix=""):
        return self.lm.prompt(question, passages, prefix)

    def encode(self, text):
        return self.lm.encode(text)

    def decode(self, ids):
        return self.lm.decode(ids)

    def generate(self, prompt_text, max_tokens=64):
        key = (prompt_text, max_tokens)
        if key not in self._gen:
            t0 = time.perf_counter()
            self._gen[key] = (self.lm.generate(prompt_text, max_tokens), time.perf_counter() - t0)
            self.n_real_generate += 1
        g, dt = self._gen[key]
        self.ledger.spent += dt
        return g

    def attention(self, ids):
        key = tuple(ids)
        if key not in self._att:
            t0 = time.perf_counter()
            self._att[key] = (self.lm.attention(ids), time.perf_counter() - t0)
            self.n_real_attention += 1
        a, dt = self._att[key]
        self.ledger.spent += dt
        return a


class CachedRetriever:
    def __init__(self, retriever, ledger):
        self.r, self.ledger, self._c, self.n_real = retriever, ledger, {}, 0

    def search(self, query, k=5):
        key = (query, k)
        if key not in self._c:
            t0 = time.perf_counter()
            self._c[key] = (self.r.search(query, k=k), time.perf_counter() - t0)
            self.n_real += 1
        hits, dt = self._c[key]
        self.ledger.spent += dt
        return hits


KEEP = ("answer", "n_retrieval_calls", "n_lm_calls", "n_attention_passes", "triggers", "retrieval_queries",
        "retrieved_docids")


def sweep(method, param, grid, item, model, tok, retriever, lm=None, step1_score=None, **cfg) -> dict:
    """Run method.run(item, ..., **{param: t}) for every t in grid through shared caches."""
    if lm is None:
        from src.baselines._lm import MLXLM

        lm = MLXLM(model, tok)
    t0 = time.perf_counter()
    led = _Ledger()
    clm, cret = CachedLM(lm, led), CachedRetriever(retriever, led)
    runs = []
    for t in grid:
        led.spent = 0.0
        out = method.run(item, model, tok, cret, lm=clm, **{**cfg, param: t})
        runs.append({"threshold": t, **{k: out[k] for k in KEEP if k in out}, "latency_s": led.spent})
    row = {
        "param": param,
        "grid": list(grid),
        "sweep": runs,
        "step1_score": step1_score(clm, item) if step1_score else None,
        "n_real_generate": clm.n_real_generate,
        "n_real_attention": clm.n_real_attention,
        "n_real_retrieval": cret.n_real,
        "latency_s": time.perf_counter() - t0,  # actual wall time of the whole sweep for this question
        "baseline_config": {k: v for k, v in out.get("baseline_config", {}).items() if k != param},
    }
    # top-level answer / counters = the method's published default threshold (row stays usable as a baseline row)
    d = next(r for r in runs if r["threshold"] == method.DEFAULTS[param])
    row.update(answer=d["answer"], n_retrieval_calls=d["n_retrieval_calls"], n_lm_calls=d["n_lm_calls"],
               default_threshold=method.DEFAULTS[param])
    return row
