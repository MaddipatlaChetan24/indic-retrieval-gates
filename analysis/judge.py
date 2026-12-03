"""LLM-judge validation sample: export 100 answers per language for hand labels; report agreement once labelled.

analysis/judge_check.csv columns:
  uid, model, lang, pass, id, question, gold_answers, answer, auto_in_acc, auto_f1, judge_correct, human_correct
Stratified per language: `robust_only` = answers correct ONLY under script-robust / answers_en matching (up to 30,
to estimate that rule's false-positive rate), `main` = all other (question, pass) units split over passes.
`weight` = stratum-cell population / sampled, so overall agreement can be reweighted to the population.
`judge_correct` is filled by the LLM-judge run, `human_correct` (0/1) by hand. The file is never overwritten
once any human label exists.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.stats import cohen_kappa

COLS = ["uid", "model", "lang", "pass", "id", "question", "gold_answers", "gold_answers_en", "answer", "auto_in_acc",
        "auto_in_acc_strict", "auto_f1", "stratum", "weight", "judge_correct", "human_correct"]


def export(df: pd.DataFrame, path: Path, per_lang: int = 100, seed: int = 13, robust_max: int = 30) -> str:
    path = Path(path)
    if path.exists():
        old = pd.read_csv(path)
        if old["human_correct"].notna().any() or old["judge_correct"].notna().any():
            return f"kept existing {path} (labels present)"
    rng = np.random.default_rng(seed)
    rows = []
    for lang, g in df.groupby("lang", sort=False):
        g = g[g.split == "test"] if (g.split == "test").sum() >= per_lang // 2 else g
        # units = (question, pass); stratum robust_only = correct only under script-robust / answers_en matching
        units = []
        for p in ("cb", "rag"):
            if f"{p}_answer" not in g or g[f"{p}_answer"].isna().all():
                continue
            gg = g[g[f"{p}_answer"].notna()]
            strict = gg.get(f"{p}_in_acc_strict", gg[f"{p}_in_acc"])
            units += [(r, p, bool(r[f"{p}_in_acc"] == 1 and s_ == 0)) for (_, r), s_ in zip(gg.iterrows(), strict)]
        robust = [u for u in units if u[2]]
        main = [u for u in units if not u[2]]
        k_rob = min(robust_max, len(robust))
        cells = [("robust_only", None, robust, k_rob)]
        passes = sorted({u[1] for u in main})
        k_main = per_lang - k_rob
        for i, p in enumerate(passes):  # main stratum: split evenly over passes
            pool = [u for u in main if u[1] == p]
            cells.append(("main", p, pool, min(len(pool), k_main // len(passes) + (i < k_main % len(passes)))))
        for stratum, _, pool, k in cells:
            for j in (rng.choice(len(pool), k, replace=False) if k else []):
                r, p, _ = pool[j]
                rows.append(dict(uid=f"{r.model}|{lang}|{p}|{r.id}", model=r.model, lang=lang,
                                 pass_="closed_book" if p == "cb" else "rag", id=r.id, question=r.question,
                                 gold_answers=json.dumps(list(r.answers), ensure_ascii=False),
                                 gold_answers_en=json.dumps(list(r.get("answers_en", []) or []), ensure_ascii=False),
                                 answer=r[f"{p}_answer"], auto_in_acc=r[f"{p}_in_acc"],
                                 auto_in_acc_strict=r.get(f"{p}_in_acc_strict", np.nan), auto_f1=round(r[f"{p}_f1"], 4),
                                 stratum=stratum, weight=len(pool) / k, judge_correct=None, human_correct=None))
    out = pd.DataFrame(rows).rename(columns={"pass_": "pass"})[COLS]
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return f"wrote {len(out)} rows to {path}"


def agreement(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    j = pd.read_csv(path)
    h = j[j["human_correct"].notna()]
    if h.empty:
        return pd.DataFrame()
    rows = []
    for lang, g in list(h.groupby("lang")) + [("all", h)]:
        for other in ("auto_in_acc", "judge_correct"):
            gg = g[g[other].notna()]
            if gg.empty:
                continue
            a, b = gg["human_correct"].astype(int), gg[other].astype(int)
            w = gg["weight"].to_numpy(float) if "weight" in gg else np.ones(len(gg))
            rob = gg["stratum"].eq("robust_only") if "stratum" in gg else pd.Series(False, index=gg.index)
            rows.append(dict(lang=lang, vs=other, n=len(gg), agreement=float((a == b).mean()),
                             agreement_weighted=float(np.average(a == b, weights=w)), kappa=cohen_kappa(a, b),
                             n_robust_only=int(rob.sum()),
                             robust_only_false_pos_rate=float((a[rob] == 0).mean()) if rob.any() else np.nan))
    return pd.DataFrame(rows)
