"""Strict-matching re-analysis (REVIEW.md item 5).

    python -m analysis.make_all --results results --out analysis/strict --strict-match --no-en-aliases
    python -m analysis.strict --robust analysis/tables --strict analysis/strict/tables --out analysis/tables

The first command rebuilds every table with strict In-Accuracy (gold answers in the question's language, exact
normalised containment: no transliteration keys, no English gold aliases), which also changes the gain labels.
`python -m analysis.make_all` runs it automatically into {out}/strict (skip with --no-strict).
This module writes tables/strict_vs_robust.csv: the headline numbers side by side.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.tables import write

ALPHA = 0.2
SETTINGS = ("full_lang", "en_gate+lang_thr", "en_only", "lang_thr:max_entropy", "en_thr:max_entropy")
AUC_METHODS = ("max_entropy", "perplexity", "probe_en", "gate_lang")
BUDGET_METHODS = ("oracle", "gate_lang", "max_entropy", "random")


def _read(d: Path, name: str) -> pd.DataFrame:
    p = Path(d) / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def _long(T: dict) -> pd.DataFrame:
    """One row per (model, lang, quantity) with value (+ CI where the source table has one)."""
    rows = []

    def put(model, lang, q, v, lo=np.nan, hi=np.nan):
        rows.append(dict(model=model, lang=lang, quantity=q, value=float(v), lo=float(lo), hi=float(hi)))
    a = T["accuracy"].rename(columns={"pass": "pass_"})
    if not a.empty:
        for x in a[(a.metric == "in_acc")].itertuples():
            put(x.model, x.lang, f"{x.pass_}_in_acc_{x.split}", x.value, x.lo, x.hi)
    c = T["gain_classes"]
    if not c.empty:
        for x in c[c.subset == "all"].itertuples():
            for k in ("helps", "hurts", "wasted", "useless"):
                put(x.model, x.lang, f"rate_{k}", getattr(x, k))
    r = T["rq1_auc"]
    if not r.empty:
        for x in r[r.method.isin(AUC_METHODS)].itertuples():
            put(x.model, x.lang, f"auc_{x.target}:{x.method}", x.auc, x.lo, x.hi)
    s = T["settings"]
    if not s.empty:
        for x in s[(s.alpha.round(3) == ALPHA) & s.setting.isin(SETTINGS)].itertuples():
            for k in ("fnr", "budget", "acc_in"):
                put(x.model, x.lang, f"{x.setting}@{ALPHA}:{k}", getattr(x, k))
        within = s[s.setting.isin(SETTINGS)].assign(ok=lambda d: d.fnr <= d.alpha + 1e-9)
        for (m, st), g in within.groupby(["model", "setting"], sort=False):
            put(m, "all", f"{st}:cells_within_alpha_of_{len(g)}", g.ok.sum())
    b = T["budget_auc"]
    if not b.empty:
        for x in b[b.method.isin(BUDGET_METHODS)].itertuples():
            put(x.model, x.lang, f"budget_auc:{x.method}", x.auc, x.lo, x.hi)
    return pd.DataFrame(rows)


def compare(robust_dir: Path, strict_dir: Path) -> pd.DataFrame:
    names = ("accuracy", "gain_classes", "rq1_auc", "settings", "budget_auc")
    R = _long({n: _read(robust_dir, n) for n in names})
    S = _long({n: _read(strict_dir, n) for n in names})
    if R.empty or S.empty:
        return pd.DataFrame()
    k = ["model", "lang", "quantity"]
    t = R.merge(S, on=k, how="outer", suffixes=("_robust", "_strict"))
    t["strict_minus_robust"] = t.value_strict - t.value_robust
    return t


def tex_view(t: pd.DataFrame) -> pd.DataFrame:
    if t.empty:
        return t
    keep = ["cb_in_acc_test", "rag_in_acc_test", "rate_helps", "auc_helps:max_entropy", "auc_cb_wrong:max_entropy",
            f"full_lang@{ALPHA}:fnr", f"full_lang@{ALPHA}:budget", f"full_lang@{ALPHA}:acc_in"]
    t = t[t.quantity.isin(keep)]
    t = t.assign(v=[f"{a:.3f} / {b:.3f}" for a, b in zip(t.value_robust, t.value_strict)])
    p = t.pivot_table(index=["model", "quantity"], columns="lang", values="v", aggfunc="first", sort=False)
    return p.reindex(columns=[l for l in ("en", "hi", "te", "ta", "bn") if l in p.columns]).reset_index()


def write_table(robust_dir: Path, strict_dir: Path, out_dir: Path) -> pd.DataFrame:
    t = compare(robust_dir, strict_dir)
    if not t.empty:
        write(t, out_dir, "strict_vs_robust", caption="Headline numbers, script-robust / strict In-Accuracy",
              tex_df=tex_view(t))
    return t


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--robust", default="analysis/tables")
    ap.add_argument("--strict", default="analysis/strict/tables")
    ap.add_argument("--out", default="analysis/tables")
    a = ap.parse_args(argv)
    t = write_table(Path(a.robust), Path(a.strict), Path(a.out))
    print(t.round(3).to_string() if not t.empty else "missing tables")


if __name__ == "__main__":
    main()
