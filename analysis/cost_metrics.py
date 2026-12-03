"""Secondary accuracy metrics and wall-clock latency per method (REVIEW.md item 12), from saved generations only.

    python -m analysis.cost_metrics --results results --out analysis [--models ...]

tables/f1_em.csv: In-Accuracy, token F1 and exact match on the test split (bootstrap 95% CI) for closed-book (never),
always-RAG, and the decision of each gate setting at alpha (default 0.2), using the same retrieve decisions as
tables/settings.csv.
tables/latency.csv: mean seconds per question. Components are the saved latency_s of each pass (generation only)
and retrieval_latency_s of the RAG pass (BM25 search; hits were served from the on-disk cache, so this is small).
A gated method costs closed-book generation + translated-question generation if it uses the cross-lingual feature
+ one BM25 search if it uses BM25 features or retrieves + RAG generation if it retrieves; always-RAG = search + RAG
generation. FLARE / DRAGIN: their own saved latency_s (includes their retrievals) on their 200-question test ids,
with the other methods recomputed on the same ids (id_set=baseline_ids). The question MT (NLLB) of native Indic
questions was done offline during data building and is not timed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.experiments import _uses_bm25, _uses_xling, labelled, settings_table
from analysis.load import LANG_ORDER, read_jsonl
from analysis.stats import N_BOOT, bootstrap_ci
from analysis.tables import write

SETTINGS = ("en_only", "en_gate+lang_thr", "full_lang", "pooled+mondrian", "lang_thr:max_entropy", "en_thr:max_entropy")
METRICS = ("in_acc", "f1", "em")


def _decisions(df, info, alpha, risk="fnr"):
    _, dec = settings_table(df, info, (alpha,), risk, single=("max_entropy",))
    return {(l, s): dict(zip(ids, ret)) for (a, l, s), (ids, _, ret) in dec.items()}


def f1_em_table(df: pd.DataFrame, info: dict, alpha: float = 0.2, n_boot=N_BOOT, settings=SETTINGS) -> pd.DataFrame:
    d = labelled(df)
    test = d[d.split == "test"]
    dec = _decisions(df, info, alpha)
    rows = []
    for l in [l for l in LANG_ORDER if l in set(test.lang)]:
        g = test[test.lang == l]
        meths = [("never", None), ("always", None)] + [(s, alpha) for s in settings if (l, s) in dec] + [("oracle", None)]
        for name, a in meths:
            ret = np.array([dec[(l, name)][i] for i in g.id], bool)
            r = dict(lang=l, method=name, alpha=a, n=len(g), budget=float(ret.mean()))
            for met in METRICS:
                v = np.where(ret, g[f"rag_{met}"].to_numpy(float), g[f"cb_{met}"].to_numpy(float))
                pt, lo, hi = bootstrap_ci(np.mean, v, n_boot=n_boot)
                r.update({met: pt, f"{met}_lo": lo, f"{met}_hi": hi})
            rows.append(r)
    return pd.DataFrame(rows)


def _retrieval_latency(results: Path, model: str, lang: str) -> dict:
    p = Path(results) / model / lang / "rag.jsonl"
    return {r["id"]: r.get("retrieval_latency_s", np.nan) for r in read_jsonl(p)} if p.exists() else {}


def latency_table(df: pd.DataFrame, info: dict, results: Path, model: str, alpha: float = 0.2,
                  settings=SETTINGS) -> pd.DataFrame:
    d = labelled(df)
    test = d[d.split == "test"]
    dec = _decisions(df, info, alpha)
    rows = []
    for l in [l for l in LANG_ORDER if l in set(test.lang)]:
        g = test[test.lang == l]
        rl = _retrieval_latency(results, model, l)
        comp = pd.DataFrame(dict(id=g.id.to_numpy(), cb=g["cb_latency"].to_numpy(float),
                                 rag=g["rag_latency"].to_numpy(float),
                                 tr=g["tr_latency"].to_numpy(float) if "tr_latency" in g else np.nan,
                                 search=[rl.get(i, np.nan) for i in g.id]))
        n_untimed = int(comp.search.isna().sum())  # rows without retrieval_latency_s: search counted as 0 s
        comp["search"] = comp.search.fillna(0.0)
        base = {}
        ldir = Path(results) / model / l
        for f in sorted(ldir.glob("baseline_*.jsonl")) if ldir.exists() else []:
            base[f.stem[len("baseline_"):]] = {r["id"]: r for r in read_jsonl(f)}
        id_sets = {"test": set(g.id)}
        for b, rs in base.items():
            id_sets[f"{b}_ids"] = set(g.id) & set(rs)
        for set_name, ids in id_sets.items():
            c = comp[comp.id.isin(ids)]
            if c.empty:
                continue
            n = len(c)

            def add(method, lat, lm, retr, a=None):
                rows.append(dict(lang=l, id_set=set_name, method=method, alpha=a, n=n, n_search_untimed=n_untimed,
                                 latency_s=float(np.nanmean(lat)), latency_median_s=float(np.nanmedian(lat)),
                                 lm_calls=float(np.mean(lm)), retr_rate=float(np.mean(retr))))
            add("never", c.cb, np.ones(n), np.zeros(n))
            add("always", c.search + c.rag, np.ones(n), np.ones(n))
            for s in settings:
                if (l, s) not in dec:
                    continue
                score = {"en_only": "gate_en", "en_gate+lang_thr": "gate_en", "full_lang": "gate_lang",
                         "pooled+mondrian": "gate_pooled"}.get(s, s.split(":")[-1])
                ret = np.array([dec[(l, s)][i] for i in c.id], bool)
                x = _uses_xling(score, info, l)
                srch = ret | _uses_bm25(score, info)
                lat = c.cb.to_numpy() + (np.nan_to_num(c.tr.to_numpy()) if x else 0) + srch * c.search.to_numpy() \
                    + ret * c.rag.to_numpy()
                add(s, lat, 1 + x + ret, ret, alpha)
            for b, rs in base.items():
                if set_name != f"{b}_ids":
                    continue
                r = [rs[i] for i in c.id]
                add(f"baseline:{b}", [x.get("latency_s", np.nan) for x in r], [x.get("n_lm_calls", np.nan) for x in r],
                    [(x.get("n_retrieval_calls") or 0) > 0 for x in r])
    return pd.DataFrame(rows)


def f1_tex(t: pd.DataFrame) -> pd.DataFrame:
    if t.empty:
        return t
    return pd.DataFrame(dict(model=t.model, lang=t.lang, method=t.method, budget=t.budget,
                             **{m: [f"{a:.3f} [{b:.3f}, {c:.3f}]" for a, b, c in zip(t[m], t[f"{m}_lo"], t[f"{m}_hi"])]
                                for m in METRICS}))


def write_tables(f1: pd.DataFrame, lat: pd.DataFrame, tdir: Path):
    if not f1.empty:
        write(f1, tdir, "f1_em", caption="In-Accuracy, token F1 and exact match, test split", tex_df=f1_tex(f1))
    if not lat.empty:
        write(lat, tdir, "latency", caption="Mean wall-clock seconds per question")


def main(argv=None):
    from analysis.frames import add_common_args, frames_from_args
    from analysis.guarantee import with_model
    ap = add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--alpha", type=float, default=0.2)
    args = ap.parse_args(argv)
    np.seterr(all="ignore")
    fs, ls = [], []
    for m, df, info in frames_from_args(args):
        fs.append(with_model(f1_em_table(df, info, args.alpha, args.n_boot), m))
        ls.append(with_model(latency_table(df, info, Path(args.results), m, args.alpha), m))
    cat = lambda ts: pd.concat([t for t in ts if not t.empty], ignore_index=True)  # noqa: E731
    f, lt = cat(fs), cat(ls)
    write_tables(f, lt, Path(args.out) / "tables")
    print(f.round(3).to_string())
    print(lt[lt.id_set == "test"].round(3).to_string())


if __name__ == "__main__":
    main()
