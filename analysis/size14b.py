"""Size trend on matched rows: Qwen2.5-1.5B, Qwen2.5-7B, Llama-3.1-8B and Qwen2.5-14B on exactly the same
gold-ok cal+test ids per language (DECISIONS.md #22).

    python -m analysis.size14b --results results --data data/processed --out analysis

Qwen2.5-14B was run only on the 313 gold-ok cal+test rows per language, so it has no train rows: every quantity
here needs no training (closed-book / RAG In-Accuracy, gain classes, untrained-signal ROC-AUC, per-language CRC
threshold on max entropy fitted on cal, evaluated on test, translated pass). LAG (and the en-trained probe) need
train rows and are NOT computed for any model here. Wired into make_all when results/qwen2.5-14b exists.

Writes {out}/tables/size_trend_313.csv|.tex (one row per model x language) and size_trend_313_check.csv
(spot-checks against the full-pipeline tables for the models that have them).
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.load import LANG_ORDER, build_frame, discover, filter_gold, read_jsonl
from analysis.review2 import boot_auc
from analysis.stats import auc, mcnemar
from analysis.tables import ci_str, write
from src.conformal import apply_thresholds, crc_threshold, realized_risk

MODELS = ["qwen2.5-1.5b", "qwen2.5-7b", "llama3.1-8b", "qwen2.5-14b"]
PARTIAL = "qwen2.5-14b"
SIGNALS = {"maxent": "max_entropy", "ppl": "perplexity"}
ALPHA = 0.2
N_BOOT, N_BOOT_DIFF, SEED = 1000, 10_000, 13


def available(results: Path) -> bool:
    return PARTIAL in discover(Path(results), include_partial=True)


def load_matched(results: Path, data: Path, models=MODELS) -> tuple[dict, dict]:
    """{model: frame} restricted to gold-ok cal+test rows, then to the ids every model has (per language)."""
    found = discover(Path(results), include_partial=True)
    frames = {}
    for m in [m for m in models if m in found]:
        df, _ = build_frame(Path(results), Path(data), m)
        if df.empty or "label" not in df:
            continue
        df, _ = filter_gold(df, {}, "ok")
        frames[m] = df[df.split.isin(["cal", "test"]) & df.label.notna()].reset_index(drop=True)
    langs = [l for l in LANG_ORDER if all(l in set(f.lang) for f in frames.values())]
    ids = {l: set.intersection(*[set(f.id[f.lang == l]) for f in frames.values()]) for l in langs}
    info = {}
    for m, f in frames.items():
        for l in langs:
            n_own = int((f.lang == l).sum())
            if n_own != len(ids[l]):
                warnings.warn(f"{m} {l}: {n_own} gold-ok cal+test rows, {len(ids[l])} shared by all models")
            info[(m, l)] = n_own
        keep = np.array([i in ids.get(l, ()) for i, l in zip(f.id, f.lang)], bool)
        frames[m] = f[keep].reset_index(drop=True)
    return frames, info


def _boot_mean(x, rng, n_boot):
    x = np.asarray(x, float)
    bs = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return float(x.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))


def _paired(a, b, rng, n_boot):
    d = np.asarray(a, float) - np.asarray(b, float)
    bs = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return float(d.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975)), \
        float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))


def _auc_ci(y, s, rng, n_boot):
    y, s = np.asarray(y, bool), np.asarray(s, float)
    if len(y) < 2 or y.all() or not y.any():
        return np.nan, np.nan, np.nan
    bs = boot_auc(y, s, rng.integers(0, len(y), (n_boot, len(y))))
    bs = bs[~np.isnan(bs)]
    return auc(y, s), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))


def _targets(g: pd.DataFrame) -> dict:
    """target -> (row mask, binary label). within = closed-book-wrong rows only: helps (1) vs useless (0)."""
    within = g.label.isin(["helps", "useless"]).to_numpy()
    return {"cbw": (np.ones(len(g), bool), g.cb_wrong.to_numpy(bool)),
            "gain": (np.ones(len(g), bool), g.helps.to_numpy(bool)),
            "within": (within, g.helps.to_numpy(bool))}


def cell(g: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED, alpha: float = ALPHA) -> dict:
    """All matched-row statistics for one model x language (rows = gold-ok cal+test)."""
    rng = np.random.default_rng(seed)
    r = dict(n=len(g), n_cal=int((g.split == "cal").sum()), n_test=int((g.split == "test").sum()))
    for p in ("cb", "rag"):
        r[f"{p}_acc"], r[f"{p}_acc_lo"], r[f"{p}_acc_hi"] = _boot_mean(g[f"{p}_in_acc"], rng, n_boot)
    for c in ("helps", "hurts", "wasted", "useless"):
        r[c] = float((g.label == c).mean())
    r["n_helps"], r["n_useless"] = int((g.label == "helps").sum()), int((g.label == "useless").sum())
    for k, sig in SIGNALS.items():
        for t, (mask, y) in _targets(g).items():
            r[f"{k}_auc_{t}"], r[f"{k}_auc_{t}_lo"], r[f"{k}_auc_{t}_hi"] = _auc_ci(y[mask], g[sig].to_numpy()[mask], rng, n_boot)
    # per-language CRC threshold on max entropy: fit on cal, evaluate on test (risk = missed-gain rate among helps)
    cal, te = g[g.split == "cal"], g[g.split == "test"]
    if len(cal) and len(te):
        tau = crc_threshold(cal.max_entropy.to_numpy(), cal.helps.to_numpy(bool), alpha, "fnr")
        ret = apply_thresholds(te.max_entropy.to_numpy(), np.zeros(len(te)), tau)
        acc = np.where(ret, te.rag_in_acc, te.cb_in_acc).astype(float)
        d, lo, hi, p = _paired(acc, te.rag_in_acc, rng, n_boot)
        r.update(crc_tau=tau, crc_miss=realized_risk(ret, te.helps.to_numpy(bool), "fnr"), crc_n_test_helps=int(te.helps.sum()),
                 crc_budget=float(ret.mean()), crc_acc=float(acc.mean()), always_acc_test=float(te.rag_in_acc.mean()),
                 crc_minus_always=d, crc_minus_always_lo=lo, crc_minus_always_hi=hi, crc_minus_always_p=p,
                 crc_vs_always_mcnemar_p=mcnemar(acc, te.rag_in_acc)["p"])
    if "tr_in_acc" in g and g.lang.iloc[0] != "en":
        par = g[(g.subset == "parallel") & g.tr_in_acc.notna()]
        if len(par):
            d, lo, hi, p = _paired(par.tr_in_acc, par.cb_in_acc, rng, n_boot)
            r.update(n_parallel=len(par), tr_acc_parallel=float(par.tr_in_acc.mean()), cb_acc_parallel=float(par.cb_in_acc.mean()),
                     tr_minus_cb=d, tr_minus_cb_lo=lo, tr_minus_cb_hi=hi, tr_minus_cb_p=p,
                     tr_vs_cb_mcnemar_p=mcnemar(par.tr_in_acc, par.cb_in_acc)["p"])
    return r


def indic_minus_en(df: pd.DataFrame, n_boot: int = N_BOOT_DIFF, seed: int = SEED) -> pd.DataFrame:
    """AUC(lang) - AUC(en) per signal x target (cbw, gain), independent resampling per language (as rq1_diff_all)."""
    rows = []
    e = df[df.lang == "en"]
    if e.empty:
        return pd.DataFrame()
    for l in [l for l in LANG_ORDER if l in set(df.lang) and l != "en"]:
        g = df[df.lang == l]
        for k, sig in SIGNALS.items():
            for t, col in (("cbw", "cb_wrong"), ("gain", "helps")):
                rng = np.random.default_rng(seed)
                yl, sl, ye, se = g[col].to_numpy(bool), g[sig].to_numpy(float), e[col].to_numpy(bool), e[sig].to_numpy(float)
                bs = boot_auc(yl, sl, rng.integers(0, len(yl), (n_boot, len(yl)))) - \
                    boot_auc(ye, se, rng.integers(0, len(ye), (n_boot, len(ye))))
                v = bs[~np.isnan(bs)]
                rows.append({"lang": l, f"diff_{k}_{t}": auc(yl, sl) - auc(ye, se), f"diff_{k}_{t}_lo": float(np.quantile(v, .025)),
                             f"diff_{k}_{t}_hi": float(np.quantile(v, .975)),
                             f"diff_{k}_{t}_p": float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))})
    return pd.DataFrame(rows).groupby("lang", sort=False).first().reset_index()


def table(frames: dict, n_boot: int = N_BOOT, n_boot_diff: int = N_BOOT_DIFF, seed: int = SEED, alpha: float = ALPHA) -> pd.DataFrame:
    rows = []
    for m, df in frames.items():
        dif = indic_minus_en(df, n_boot_diff, seed)
        for l in [l for l in LANG_ORDER if l in set(df.lang)]:
            r = dict(model=m, lang=l, **cell(df[df.lang == l], n_boot, seed, alpha))
            if not dif.empty and l in set(dif.lang):
                r.update(dif[dif.lang == l].drop(columns="lang").iloc[0].to_dict())
            rows.append(r)
    t = pd.DataFrame(rows)
    t["lag"] = "not computed (needs train rows; qwen2.5-14b has none)"
    return t


def tex_view(t: pd.DataFrame) -> pd.DataFrame:
    f = lambda x, k, d=2: ci_str(x.get(k), x.get(f"{k}_lo"), x.get(f"{k}_hi"), d)  # noqa: E731
    return pd.DataFrame([{"Model": x["model"], "Lang": x["lang"], "CB": f(x, "cb_acc"), "RAG": f(x, "rag_acc"),
                          "Helps": f"{x['helps']:.2f}", "MaxEnt AUC err": f(x, "maxent_auc_cbw"),
                          "MaxEnt AUC gain": f(x, "maxent_auc_gain"), "MaxEnt AUC within": f(x, "maxent_auc_within"),
                          "CRC miss/budget": f"{x.get('crc_miss', np.nan):.2f} / {x.get('crc_budget', np.nan):.2f}",
                          "CRC - Always": f(x, "crc_minus_always", 3)} for x in t.to_dict("records")])


def check(results: Path, data: Path, tables: Path, frames: dict, alpha: float = ALPHA) -> pd.DataFrame:
    """One spot-check per model: closed-book In-Acc on the matched TEST ids recomputed straight from the raw jsonl
    vs tables/size_trend.csv (test split), and the matched-row max-entropy CRC vs settings.csv lang_thr:max_entropy.
    qwen2.5-14b: matched ids == its own 313 rows (nothing to compare against)."""
    from src.evaluate import score_row
    from analysis.load import load_meta
    st = pd.read_csv(tables / "size_trend.csv") if (tables / "size_trend.csv").exists() else pd.DataFrame()
    se = pd.read_csv(tables / "settings.csv") if (tables / "settings.csv").exists() else pd.DataFrame()
    rows = []
    for m, df in frames.items():
        for l in [l for l in LANG_ORDER if l in set(df.lang)]:
            g = df[df.lang == l]
            test_ids = set(g.id[g.split == "test"])
            meta = load_meta(Path(data), l)
            raw = {r["id"]: r for r in read_jsonl(Path(results) / m / l / "closed_book.jsonl")}
            al = {i: meta.get(i, {}).get("answers_en") or [] for i in raw}
            acc_raw = float(np.mean([score_row(raw[i], al.get(i) or [])["in_acc"] for i in sorted(test_ids)]))
            r = dict(model=m, lang=l, n_matched=len(g), n_raw_rows=len(raw), n_test=len(test_ids), cb_test_acc_raw=acc_raw)
            a = st[(st.model == m) & (st.lang == l)] if not st.empty else st
            if len(a):
                r.update(cb_test_acc_size_trend=float(a.cb_in_acc.iloc[0]), size_trend_n_test=int(a.n_test.iloc[0]))
            s = se[(se.model == m) & (se.lang == l) & (se.setting == "lang_thr:max_entropy") & np.isclose(se.alpha, alpha)] if not se.empty else se
            mine = cell(g, n_boot=10)
            r.update(crc_miss=mine.get("crc_miss"), crc_budget=mine.get("crc_budget"), crc_acc=mine.get("crc_acc"))
            if len(s):
                r.update(settings_fnr=float(s.fnr.iloc[0]), settings_budget=float(s.budget.iloc[0]), settings_acc=float(s.acc_in.iloc[0]))
            rows.append(r)
    t = pd.DataFrame(rows)
    if "cb_test_acc_size_trend" in t:
        t["acc_match"] = pd.Series(np.isclose(t.cb_test_acc_raw, t.cb_test_acc_size_trend)).where(t.cb_test_acc_size_trend.notna())
    if "settings_fnr" in t:
        t["crc_match"] = pd.Series(np.isclose(t.crc_miss, t.settings_fnr) & np.isclose(t.crc_budget, t.settings_budget)
                                   & np.isclose(t.crc_acc, t.settings_acc)).where(t.settings_fnr.notna())
    return t


def summary(t: pd.DataFrame) -> list[str]:
    L = []
    for x in t.to_dict("records"):
        s = (f"{x['model']} {x['lang']} (n={x['n']}): cb {x['cb_acc']:.3f} RAG {x['rag_acc']:.3f} helps {x['helps']:.3f}; "
             f"maxent AUC err {x['maxent_auc_cbw']:.3f} gain {x['maxent_auc_gain']:.3f} within {x['maxent_auc_within']:.3f}; "
             f"CRC@{ALPHA} miss {x.get('crc_miss', np.nan):.2f} budget {x.get('crc_budget', np.nan):.2f} "
             f"acc-always {x.get('crc_minus_always', np.nan):+.3f}")
        if x["lang"] != "en":
            s += (f"; diff gain {x.get('diff_maxent_gain', np.nan):+.3f} [{x.get('diff_maxent_gain_lo', np.nan):+.3f}, "
                  f"{x.get('diff_maxent_gain_hi', np.nan):+.3f}] err {x.get('diff_maxent_cbw', np.nan):+.3f}; "
                  f"translated−cb (parallel) {x.get('tr_minus_cb', np.nan):+.3f}")
        L.append(s)
    return L


def run(results, data, out, n_boot: int = N_BOOT, n_boot_diff: int = N_BOOT_DIFF, seed: int = SEED) -> pd.DataFrame:
    tdir = Path(out) / "tables"
    frames, _ = load_matched(Path(results), Path(data))
    if PARTIAL not in frames:
        print(f"size14b: {PARTIAL} not found, skipped")
        return pd.DataFrame()
    t = table(frames, n_boot, n_boot_diff, seed)
    write(t, tdir, "size_trend_313", caption="Size trend on the same gold-ok cal+test ids per language (In-Acc; "
          "AUC of max entropy for closed-book error, gain (helps) and within-error (helps vs useless), 95\\% bootstrap CI; "
          f"per-language CRC on max entropy, cal to test, alpha={ALPHA}). LAG not computed: 14B has no train rows.",
          tex_df=tex_view(t))
    check(Path(results), Path(data), tdir, frames).to_csv(tdir / "size_trend_313_check.csv", index=False)
    print("\n".join(summary(t)))
    return t


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="analysis")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--n-boot-diff", type=int, default=N_BOOT_DIFF)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args(argv)
    np.seterr(all="ignore")
    run(a.results, a.data, a.out, a.n_boot, a.n_boot_diff, a.seed)


if __name__ == "__main__":
    main()
