"""Offline evaluation of tuned-threshold FLARE / DRAGIN from one-pass sweep files (threshold_sweep.py).

Input rows: results/{model}/{lang}/tune_{flare,dragin}.jsonl (gold-ok cal + test rows), each with a
`sweep` list of per-threshold runs. Output: analysis/tables/baseline_tuned.csv (written by
analysis/make_all.py when tune files exist), one row per model x lang x method x tuning:
  tuning = default     published threshold (FLARE theta=0.8, DRAGIN 1.0)
           en_tuned    threshold selected on ENGLISH cal rows, applied unchanged to every language
           lang_tuned  threshold selected on that language's own cal rows
Selection rule (fixed before seeing results; DECISIONS-style note in NOTES.md): maximise In-Accuracy on
the tuning cal rows (pure accuracy, no budget penalty); ties -> lower retrieval rate (share of questions
with >= 1 retrieval) -> fewer mean LM calls -> threshold closest to the published default.
Test metrics on the test ids shared with the existing baseline comparison (common ids), with paired exact
McNemar + paired bootstrap vs always-RAG, vs the same method at its default threshold, and vs LAG full_lang
(fixed cal/test split decisions at alpha, same ids). Cross-fit LAG decisions are not used: the tuned baselines
are themselves fixed-split (tuned on cal, evaluated on test).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TUNINGS = ("default", "en_tuned", "lang_tuned")


def _per_threshold(rows, scorer):
    """{threshold: dict(id -> (in_acc, f1, retrieved, retr_calls, lm_calls, latency))}"""
    out = {}
    for r in rows:
        for s in r["sweep"]:
            sc = scorer({**r, "answer": s["answer"]})
            out.setdefault(float(s["threshold"]), {})[r["id"]] = (
                float(sc["in_acc"]), float(sc["f1"]), (s.get("n_retrieval_calls") or 0) > 0,
                float(s.get("n_retrieval_calls") or 0), float(s.get("n_lm_calls") or 0), float(s.get("latency_s") or 0))
    return out


def select_threshold(per_t: dict, ids, default: float) -> tuple[float, float]:
    """Pure-accuracy rule with deterministic tie-breaks. Returns (threshold, tuning accuracy)."""
    ids = list(ids)
    best = None
    for t, m in per_t.items():
        if not all(i in m for i in ids) or not ids:
            continue
        v = np.array([m[i] for i in ids], float)
        key = (-round(v[:, 0].mean(), 12), round(v[:, 2].mean(), 12), round(v[:, 4].mean(), 12), abs(t - default), t)
        if best is None or key < best[0]:
            best = (key, t, float(v[:, 0].mean()))
    return (np.nan, np.nan) if best is None else (best[1], best[2])


def _test(a, b, n_boot):
    from analysis.stats import mcnemar, paired_bootstrap

    mc, pb = mcnemar(a, b), paired_bootstrap(a, b, n_boot)
    return dict(acc=float(np.mean(b)), diff=pb["diff"], lo=pb["lo"], hi=pb["hi"], p_boot=pb["p"],
                mcnemar_baseline_only=mc["a_only"], mcnemar_comparator_only=mc["b_only"], mcnemar_p=mc["p"])


def table(df: pd.DataFrame, sweeps: dict, decisions: dict | None = None, test_ids: dict | None = None,
          baseline_rows: dict | None = None, alpha: float = 0.2, n_boot: int = 1000, ref_lang: str = "en",
          scorer=None) -> pd.DataFrame:
    """df: labelled analysis frame (id, lang, split, cb_in_acc, rag_in_acc[, answers_en]); sweeps: {(lang, method):
    rows}; decisions: analysis settings decisions {(alpha, lang, setting): (ids, correct, retrieve)};
    test_ids: {lang: ids} to evaluate on (default: all test rows of df); baseline_rows: {(lang, method): rows} of the
    default-threshold runs, used only for the reproduction check column `default_matches_baseline`."""
    if scorer is None:
        from src.evaluate import score_row

        alias = dict(zip(df.id, df.answers_en)) if "answers_en" in df else {}
        scorer = lambda r: score_row(r, alias.get(r["id"]))  # noqa: E731
    d = df[df["label"].notna()] if "label" in df else df
    split = dict(zip(d.id, d.split))
    rag = dict(zip(d.id, d.rag_in_acc.astype(float)))
    per = {k: _per_threshold(v, scorer) for k, v in sweeps.items() if v}
    defaults = {k: float(v[0]["default_threshold"]) for k, v in sweeps.items() if v}
    rows = []
    for (lang, method), pt in per.items():
        dflt = defaults[(lang, method)]
        ids_all = set().union(*[set(m) for m in pt.values()])
        cal = sorted(i for i in ids_all if split.get(i) == "cal")
        test = sorted(i for i in ids_all if split.get(i) == "test")
        if test_ids is not None and lang in test_ids:
            test = sorted(set(test) & set(test_ids[lang]))
        if not test:
            continue
        chosen = {"default": (dflt, np.nan, 0)}
        chosen["lang_tuned"] = (*select_threshold(pt, cal, dflt), len(cal))
        en = per.get((ref_lang, method))
        if en is not None:
            en_cal = sorted(i for i in set().union(*[set(m) for m in en.values()]) if split.get(i) == "cal")
            chosen["en_tuned"] = (*select_threshold(en, en_cal, dflt), len(en_cal))
        dv = np.array([pt[dflt][i] for i in test], float) if dflt in pt and all(i in pt[dflt] for i in test) else None
        lag = (decisions or {}).get((alpha, lang, "full_lang"))
        lag_c = None
        if lag is not None:
            pos = {i: j for j, i in enumerate(lag[0])}
            if all(i in pos for i in test):
                lag_c = np.array([lag[1][pos[i]] for i in test], float)
        match = np.nan
        if baseline_rows and (lang, method) in baseline_rows and dv is not None:
            br = {r["id"]: r.get("answer", "") for r in baseline_rows[(lang, method)]}
            sw = {r["id"]: r["answer"] for r in sweeps[(lang, method)]}
            both = [i for i in test if i in br]
            match = float(np.mean([br[i] == sw[i] for i in both])) if both else np.nan
        for tuning in TUNINGS:
            if tuning not in chosen:
                continue
            t, cal_acc, n_cal = chosen[tuning]
            if not np.isfinite(t) or t not in pt or not all(i in pt[t] for i in test):
                continue
            v = np.array([pt[t][i] for i in test], float)
            r = dict(lang=lang, method=method, tuning=tuning, threshold=t, default_threshold=dflt, n_cal_tune=n_cal,
                     cal_acc=cal_acc, n=len(test), acc_in=v[:, 0].mean(), acc_f1=v[:, 1].mean(), retr_rate=v[:, 2].mean(),
                     retr_calls=v[:, 3].mean(), lm_calls=v[:, 4].mean(), latency_s=v[:, 5].mean(),
                     default_matches_baseline=match)
            comps = [("always_rag", np.array([rag[i] for i in test], float))]
            if dv is not None and tuning != "default":
                comps.append(("default", dv[:, 0]))
            if lag_c is not None:
                comps.append(("lag_full_lang", lag_c))
            for name, c in comps:
                r.update({f"vs_{name}_{k}": x for k, x in _test(v[:, 0], c, n_boot).items()})
            rows.append(r)
    return pd.DataFrame(rows)


def read_sweeps(results_dir, model: str, langs) -> dict:
    """{(lang, method): rows} from results/{model}/{lang}/tune_{method}.jsonl."""
    import json
    from pathlib import Path

    out = {}
    for lang in langs:
        for p in sorted((Path(results_dir) / model / lang).glob("tune_*.jsonl")):
            rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
            if rows:
                out[(lang, p.stem[len("tune_"):])] = rows
    return out
