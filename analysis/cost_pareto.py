"""Per-question cost of the matched cross-fitted gates: tokens, mean / p50 / p95 latency, and accuracy-cost Pareto
fronts (review, Major 11). Saved outputs only; no LLM.

    .venv/bin/python -m analysis.matched_gates --rows-only   # first (per-question decisions, ret__{gate})
    .venv/bin/python -m analysis.cost_pareto

Decisions: each gate's held-out decision with the accuracy-tuned threshold of its fold (referee3.tune_tau on the fold's
cal rows), exactly as matched_gates.tuned_correct. Per-question cost uses the logged values of each pass
(results/{model}/{lang}/*.jsonl): latency_s, n_prompt_tokens, generated tokens (len(token_ids)), and the BM25 search
time logged with the RAG pass (retrieval_latency_s).
  Never-RAG      closed-book pass
  Always-RAG     search + RAG pass
  gate           closed-book pass + search (always for gates with BM25 features, else only when retrieving)
                 + English-version pass (LAG with disagreement, Indic only) + RAG pass when retrieving
Not included: machine translation of native Indic questions (done offline with NLLB, not timed), the sentence
embedding of the disagreement feature, and the gates' own classifier time (milliseconds). Latencies were measured
on one laptop at batch size 1 with models already loaded (warm); peak memory and the prefill / decode split were not
logged.
-> analysis/tables/cost_pareto.csv, analysis/figures/cost_pareto__{model}.pdf
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.matched_gates import GATES

BM25_GATES = {"bm25", "bm25+question", "lag_no_xling", "lag", "twopart_marginal", "twopart_conditional",
              "gain_minus_harm"}
XLING = {"lag", "gain_minus_harm"}       # gates whose features include cross-lingual disagreement
NAMES = {"never": "Never-RAG", "always": "Always-RAG", "max_entropy": "Max entropy", "entropy_gate": "Logit features",
         "question": "Question features", "bm25": "BM25 features", "bm25+question": "BM25 + question",
         "lag_no_xling": "LAG w/o disagreement", "lag": "LAG", "twopart_marginal": "Two-part (marginal)",
         "twopart_conditional": "Two-part (conditional)", "gain_minus_harm": "Gain minus harm"}


def pass_costs(results: Path, model: str, lang: str) -> pd.DataFrame:
    out = {}
    for p, f in (("cb", "closed_book"), ("rag", "rag"), ("xl", "translated")):
        fp = results / model / lang / f"{f}.jsonl"
        if not fp.exists():
            continue
        for line in open(fp, encoding="utf-8"):
            r = json.loads(line)
            o = out.setdefault(r["id"], {})
            o[f"{p}_lat"] = r.get("latency_s", np.nan)
            o[f"{p}_tok"] = r.get("n_prompt_tokens", 0) + len(r.get("token_ids") or [])
            if p == "rag":
                o["search_lat"] = r.get("retrieval_latency_s", np.nan)
    return pd.DataFrame.from_dict(out, orient="index")


def per_question(T: pd.DataFrame, C: pd.DataFrame, g: str):
    lang = T.lang.iloc[0]
    c = C.reindex(T.id)
    if g == "never":
        return T.cb_in_acc.to_numpy(float), c.cb_lat.to_numpy(), c.cb_tok.to_numpy(), np.zeros(len(T))
    if g == "always":
        return (T.rag_in_acc.to_numpy(float), (c.search_lat + c.rag_lat).to_numpy(), c.rag_tok.to_numpy(),
                np.ones(len(T)))
    r = T[f"ret__{g}"].to_numpy(bool)
    xl = g in XLING and lang != "en"
    lat = c.cb_lat.to_numpy() + np.where(r, c.rag_lat, 0) + np.where(r | (g in BM25_GATES), c.search_lat, 0) \
        + (c.xl_lat.fillna(0).to_numpy() if xl else 0)
    tok = c.cb_tok.to_numpy() + np.where(r, c.rag_tok, 0) + (c.xl_tok.fillna(0).to_numpy() if xl else 0)
    acc = np.where(r, T.rag_in_acc, T.cb_in_acc).astype(float)
    return acc, lat, tok, r.astype(float)


def pareto(df):
    d = df.sort_values(["lat_mean", "acc"], ascending=[True, False])
    best, keep = -np.inf, []
    for _, r in d.iterrows():
        keep.append(r.acc > best + 1e-12)
        best = max(best, r.acc)
    return pd.Series(keep, index=d.index).reindex(df.index)


def main(argv=None):
    from analysis.frames import add_common_args
    args = add_common_args(argparse.ArgumentParser(description=__doc__)).parse_args(argv)
    models = args.models or ["qwen2.5-7b", "llama3.1-8b"]
    res, out = Path(args.results), Path(args.out)
    rows = []
    for m in models:
        R = pd.read_csv(out / "cache" / f"matched_gates_rows__{m}.csv")
        T = R           # test rows with ret__{gate}: held-out decisions at the fold's accuracy-tuned threshold
        for l, Tl in T.groupby("lang", sort=False):
            C = pass_costs(res, m, l)
            for g in ["never", "always"] + GATES:
                acc, lat, tok, ret = per_question(Tl, C, g)
                rows.append(dict(model=m, lang=l, gate=g, n=len(Tl), n_helps=int(Tl.helps.sum()), acc=acc.mean(),
                                 passage_injection_rate=ret.mean(),
                                 search_calls=1.0 if g == "always" or g in BM25_GATES else (0.0 if g == "never" else ret.mean()),
                                 lm_calls=(1.0 if g in ("never", "always") else 1 + ret.mean() + (g in XLING and l != "en")),
                                 tokens_mean=np.nanmean(tok), lat_mean=np.nanmean(lat), lat_p50=np.nanquantile(lat, .5),
                                 lat_p95=np.nanquantile(lat, .95)))
    D = pd.DataFrame(rows)
    D["pareto"] = D.groupby(["model", "lang"], group_keys=False).apply(pareto)
    D.to_csv(out / "tables" / "cost_pareto.csv", index=False)
    for m in models:
        langs = [l for l in ["en", "hi", "te", "bn"] if l in set(D[D.model == m].lang)]
        fig, axes = plt.subplots(1, len(langs), figsize=(7.0, 2.3), sharey=False)
        for i, (ax, l) in enumerate(zip(axes, langs)):
            g = D[(D.model == m) & (D.lang == l)]
            for _, r in g.iterrows():
                mk = "s" if r.gate in ("never", "always") else ("o" if r.gate in BM25_GATES else "^")
                ax.scatter(r.lat_mean, r.acc, marker=mk, s=18, color="#0072B2" if r.pareto else "#999999", zorder=3)
                if r.gate in ("never", "always", "lag", "bm25", "max_entropy"):
                    ax.annotate(NAMES[r.gate], (r.lat_mean, r.acc), fontsize=5.5, xytext=(2, 2), textcoords="offset points")
            f = g[g.pareto].sort_values("lat_mean")
            ax.plot(f.lat_mean, f.acc, color="#0072B2", lw=0.8)
            ax.set_title(f"({chr(97 + i)}) {l.upper()}", fontsize=8)
            ax.set_xlabel("mean latency per question (s)", fontsize=7)
            ax.tick_params(labelsize=6)
        axes[0].set_ylabel("accuracy (In-Acc)", fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "figures" / f"cost_pareto__{m}.pdf", bbox_inches="tight")
        plt.close(fig)
    show = D[D.lang != "en"][["model", "lang", "gate", "acc", "passage_injection_rate", "lm_calls", "tokens_mean",
                              "lat_mean", "lat_p50", "lat_p95", "pareto"]]
    print(show.round(3).to_string())


if __name__ == "__main__":
    main()
