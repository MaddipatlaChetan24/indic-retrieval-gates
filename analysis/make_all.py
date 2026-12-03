"""Regenerate every analysis table and figure from saved results with one command.

    python -m analysis.make_all --results results --out analysis

Writes {out}/tables/*.csv|.tex, {out}/figures/*.pdf, {out}/judge_check.csv, {out}/findings_draft.md,
{out}/manifest.json. FINDINGS.md itself is curated by hand from findings_draft.md.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import adaptive_rag as AR
from analysis import cost_metrics as CM
from analysis import guarantee as G
from analysis import guarantee_proxy as GP
from analysis import referee as RF
from analysis import referee3 as R3
from analysis import review2 as R2
from analysis import rq1_confound as RC
from analysis import strict as SM
from analysis import experiments as X
from analysis import figures as F
from analysis import judge
from analysis import offline_baselines as OB
from analysis import size14b as S14
from src.baselines import tune_thresholds as TT
from analysis import panel as PN
from analysis.load import LANG_ORDER, build_frame, discover, filter_gold, gold_counts, read_jsonl
from analysis.scoring import label, score_all
from analysis.tables import ci_str, write
from src import evaluate

REPO = Path(__file__).resolve().parents[1]


def _is_synthetic(results: Path) -> bool:
    r = results.resolve()
    return any((p / "SYNTHETIC").exists() for p in [r, *r.parents][:4])


def _guard(results: Path, out: Path):
    real_out = {(REPO / "analysis").resolve(), (REPO / "analysis" / "tables").resolve(), (REPO / "analysis" / "figures").resolve()}
    if _is_synthetic(results) and out.resolve() in real_out:
        raise SystemExit("synthetic results must not be written to analysis/ (use --out analysis/_synthetic_out)")


XLING_BINARY_CUTOFF = 0.8  # a-priori cutoff, only for tables that need a binary agree/disagree


def _xling(df: pd.DataFrame, model_name: str | None, cache: Path) -> tuple[pd.DataFrame, dict]:
    """DECISIONS.md #7: continuous agreement xling_sim = 1 if script-robust string match, else cosine similarity
    of multilingual sentence embeddings of the two answers. Gate signal xling_disagree = 1 - xling_sim (no
    learned threshold). Without an encoder, xling_sim = string match (0/1)."""
    from src.signals import TextEncoder, robust_match
    info = {"xling_embed_model": model_name, "xling_binary_cutoff_apriori": XLING_BINARY_CUTOFF}
    if "tr_answer" not in df:
        return df, info
    m = df["tr_answer"].notna() & (df["lang"] != "en")
    if not m.any():
        return df, info
    a, b = df.loc[m, "cb_answer"].fillna("").tolist(), df.loc[m, "tr_answer"].fillna("").tolist()
    sim = np.array([1.0 if robust_match(x, y) else 0.0 for x, y in zip(a, b)])
    if model_name:
        try:
            cos = np.clip(TextEncoder(model_name, cache).sim(a, b), 0.0, 1.0)
            sim = np.where(sim == 1.0, 1.0, cos)
        except Exception as e:
            warnings.warn(f"xling embedding skipped ({e}); string match only")
            info["xling_embed_model"] = None
    df.loc[m, "xling_sim"] = sim
    df.loc[m, "xling_disagree"] = 1.0 - sim
    agree = sim >= XLING_BINARY_CUTOFF
    info["xling_agree_rate_at_0.8_by_lang"] = {l: float(agree[(df.loc[m, "lang"] == l).to_numpy()].mean())
                                               for l in df.loc[m, "lang"].unique()}
    return df, info


def run(args) -> dict:
    results, out = Path(args.results), Path(args.out)
    _guard(results, out)
    evaluate.configure(script_robust=not args.strict_match, accept_en_aliases=not args.no_en_aliases)
    tdir, fdir = out / "tables", out / "figures"
    tdir.mkdir(parents=True, exist_ok=True)
    fdir.mkdir(parents=True, exist_ok=True)
    found = discover(results)
    manifest = dict(started=time.strftime("%Y-%m-%d %H:%M:%S"), args=vars(args), discovered=found,
                    synthetic=_is_synthetic(results), normalizer_fallback=evaluate.NORMALIZER_IS_FALLBACK,
                    match_options=dict(evaluate.OPTIONS), models={})
    if not found:
        print(f"no results under {results}")
        (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
        return manifest
    acc_t, cls_t, qt_t, shift_t, rq1_t, ece_t, set_t, sw_t, curv_t, bauc_t, abl_t, pt_t, pa_t, base_t, ob_t, scr_t, gen_t, gc_t, rob_t, tr_t, bcom_t, rq4_t, btest_t, tp_t, ar_t = ([] for _ in range(25))
    per_model = {}
    gr_t, rd_t, rs_t, fe_t, lt_t = ([] for _ in range(5))  # review additions (guarantee, rq1 confound, f1/em, latency)
    tun_t = []  # baseline_tuned (src/baselines/tune_thresholds.py)
    r2_parts = []  # review round 2 (analysis/review2.py); skipped in the strict pass
    do_r2 = not args.strict_match and not getattr(args, "no_review2", False)
    ref_parts = {}  # referee report analyses (analysis/referee.py); skipped in the strict pass
    gp_parts = []  # observable-proxy Mondrian groups (analysis/guarantee_proxy.py; referee round 2, New 2)
    pn_parts = []  # PANEL_REVIEW.md items 11-18, 22 (analysis/panel.py); skipped in the strict pass
    do_pn = not args.strict_match and not getattr(args, "no_panel", False)
    do_ref = not args.strict_match and not getattr(args, "no_referee", False)
    r3_frames = {}  # referee round 3 (analysis/referee3.py): A + C always, B (refit seeds) only with --referee3-refit
    for model in found:
        print(f"[{model}] loading")
        df_all, hidden_all = build_frame(results, Path(args.data), model, args.label_metric, Path(args.hits_dir),
                                     use_consistency=not getattr(args, "no_consistency", False))
        if df_all.empty:
            continue
        gc_t.append(gold_counts(df_all).assign(model=model))
        df, hidden = filter_gold(df_all, hidden_all, args.gold_filter)
        if args.gold_filter != "all" and not args.no_gold_robustness:
            rob_t.append((model, df_all, hidden_all))  # xling filled below via the shared encoder cache
        df, xinfo = _xling(df, None if args.embed_model in (None, "none") else args.embed_model,
                           out / "cache" / f"emb_{model.replace('/', '_')}.npz")
        has_labels = "label" in df and df["label"].notna().any()
        mi = dict(xling=xinfo, n_rows=len(df), n_rows_before_gold_filter=len(df_all), gold_filter=args.gold_filter, langs=list(dict.fromkeys(df.lang)), hidden_langs=list(hidden),
                  split_fallback_rows=int(df["split_fallback"].sum()), has_rag_labels=bool(has_labels))
        tag = lambda t: t.assign(model=model) if not t.empty else t  # noqa: E731
        acc_t.append(tag(X.accuracy_table(df, args.n_boot)))
        scr_t.append(tag(X.script_diagnostic(df)))
        gen_t.append(tag(X.generation_stats(df)))
        tr_t.append(tag(X.translated_pass_table(df)))
        if not has_labels:
            if do_r2:
                r2_parts.append({"accuracy_by_subset": R2._with_model(R2.accuracy_by_subset(df, args.n_boot), model)})
            warnings.warn(f"{model}: no rag pass -> no gain labels; only accuracy reported")
            manifest["models"][model] = mi
            continue
        print(f"[{model}] scoring")
        df, info = score_all(df, hidden, args.seed, ablations=not args.no_ablations)
        df, binfo = OB.add_scores(df, Path(args.hits_dir), args.adaptive_rag, out / "cache", args.seed)
        info.update(binfo)
        mi["feature_families"] = info.get("feature_families", [])
        per_model[model] = (df, info)
        cls_t.append(tag(X.class_table(df)))
        qt_t.append(tag(X.qtype_table(df)))
        shift_t.append(tag(X.signal_shift_table(df)))
        print(f"[{model}] RQ1")
        rq1_t.append(tag(X.rq1_auc(df, args.n_boot)))
        rq4_t.append(tag(X.rq4_robustness(df, args.n_boot)))
        ece_t.append(tag(X.ece_table(df)))
        print(f"[{model}] conformal settings")
        st, dec = X.settings_table(df, info, args.alphas, args.risk)
        set_t.append(tag(st))
        ob_t.append(tag(OB.table(df, info, args.alphas, args.risk)))
        sw_t.append(tag(X.label_sweep(df, args.alphas, reps=args.reps, risk=args.risk)))
        print(f"[{model}] budget curves")
        cv, ba = X.budget_curves(df, args.n_boot)
        curv_t.append(tag(cv))
        bauc_t.append(tag(ba))
        abl_t.append(tag(X.ablation_table(df, ba)))
        print(f"[{model}] statistics")
        pt_t.append(tag(X.paired_tests(dec, args.n_boot)))
        pa_t.append(tag(X.paired_auc_tests(df, args.n_boot)))
        brows = {}
        for lang in found[model]:
            for f in found[model][lang]:
                if f.startswith("baseline_") and f.endswith(".jsonl"):
                    brows[(lang, f[len("baseline_"):-len(".jsonl")])] = read_jsonl(results / model / lang / f)
        base_t.append(tag(X.online_baselines(df, brows, dec, args.alphas)))
        bcom_t.append(tag(X.budget_auc_common(df, brows, args.n_boot)))
        btest_t.append(tag(X.baseline_tests(df, brows, dec, info, 0.2, args.n_boot)))
        tsw = TT.read_sweeps(results, model, found[model])  # tuned-threshold FLARE/DRAGIN (PANEL item 20)
        if tsw:
            tun_t.append(tag(TT.table(df, tsw, dec, X.common_ids(df, brows) or None, brows, 0.2, args.n_boot)))
        tp_t.append(tag(X.twopart_components(df, args.n_boot)))
        ar_t.append(tag(X.adaptive_rag_table(df, 0.2, args.risk, args.n_boot, args.seed)))
        print(f"[{model}] re-split guarantee check, RQ1 confound, F1/EM, latency")
        gr_t.append(G.with_model(G.resplit_table(df, args.alphas, getattr(args, "resplits", G.REPS), args.seed, args.risk), model))
        rd_t.append(G.with_model(RC.diff_table(df, args.n_boot, args.seed), model))
        rs_t.append(G.with_model(RC.by_subset_table(df, args.n_boot, args.seed), model))
        fe_t.append(G.with_model(CM.f1_em_table(df, info, 0.2, args.n_boot), model))
        lt_t.append(G.with_model(CM.latency_table(df, info, results, model, 0.2), model))
        if do_r2:
            print(f"[{model}] review round 2: rq1 diff 10k, shift guarantee, Adaptive-RAG tests, p 10k, dedup, subsets")
            r2_parts.append(R2.compute(model, df, info, brows, dec, args.alphas, args.risk, args.n_boot,
                                       getattr(args, "n_boot_10k", R2.N_BOOT_10K), args.seed))
        if do_ref:
            print(f"[{model}] referee analyses: RQ1 decomposition, TOST, re-split policy ranking, shift, answer length")
            ref_parts[model] = RF.compute(model, df, info, dec, args.alphas, args.risk, args.n_boot,
                                          getattr(args, "n_boot_10k", R2.N_BOOT_10K),
                                          getattr(args, "resplits", G.REPS), args.seed, results,
                                          out / "judge_check.csv")
            gp_parts.append(GP.compute(model, df, args.alphas, getattr(args, "resplits", G.REPS), args.seed, args.risk))
        if do_ref:
            r3_frames[model] = (df, hidden)
        if do_pn:
            pn_parts.append(PN.compute(model, df, hidden, info, df_all, args.alphas, args.risk, args.n_boot, args.seed,
                                       getattr(args, "items", None), results, Path(getattr(args, "timing_csv", PN.TIMING)),
                                       getattr(args, "nested_outer", PN.B)))
        mslug = model.replace("/", "_")
        F.budget_curves(cv, st, fdir / f"budget_curves__{mslug}.pdf")
        F.rq1_auc(rq1_t[-1], fdir / f"rq1_auc__{mslug}.pdf")
        F.conformal(st, fdir / f"conformal_alpha__{mslug}.pdf")
        F.label_sweep(sw_t[-1], fdir / f"label_sweep__{mslug}.pdf")
        F.classes(cls_t[-1], fdir / f"gain_classes__{mslug}.pdf")
        manifest["models"][model] = mi

    cat = lambda ts: pd.concat([t for t in ts if not t.empty], ignore_index=True) if any(not t.empty for t in ts) else pd.DataFrame()  # noqa: E731
    T = {k: cat(v) for k, v in dict(accuracy=acc_t, gain_classes=cls_t, qtype=qt_t, signal_shift=shift_t, rq1_auc=rq1_t,
                                    ece=ece_t, settings=set_t, label_sweep=sw_t, budget_curves=curv_t,
                                    budget_auc=bauc_t, ablations=abl_t, paired_tests=pt_t, paired_auc_tests=pa_t,
                                    online_baselines=base_t, offline_baselines=ob_t, script_diagnostic=scr_t,
                                    generation_stats=gen_t, translated_pass=tr_t,
                                    budget_auc_common_ids=bcom_t, rq4_robustness=rq4_t,
                                    baseline_tests=btest_t, twopart_gate=tp_t, adaptive_rag=ar_t,
                                    baseline_tuned=tun_t).items()}
    T["size_trend"] = X.size_trend(T)
    T["gold_counts"] = cat(gc_t)
    T.update(_gold_robustness(rob_t, args))
    for name, t in T.items():
        if not t.empty:
            tex = AR.tex_view(t) if name == "adaptive_rag" else _paper_view(name, t, per_model)
            write(t, tdir, name, caption=name.replace("_", " "), tex_df=tex)
    G.write_tables(cat(gr_t), T["settings"], tdir)
    RC.write_tables(cat(rd_t), cat(rs_t), tdir)
    CM.write_tables(cat(fe_t), cat(lt_t), tdir)
    if r2_parts:
        R2.write_tables(r2_parts, tdir)
    if ref_parts:
        RF.write_tables(ref_parts, tdir)  # after latency.csv and the test tables it adds Holm columns to
        GP.write_tables(gp_parts, tdir)
        xa = [RF.xret_gold_all(results, Path(args.data), m, out / "cache", args.seed, args.risk,
                               getattr(args, "n_boot_10k", R2.N_BOOT_10K), Path(args.hits_dir),
                               None if args.embed_model in (None, "none") else args.embed_model) for m in ref_parts]
        xa = [x for x in xa if not x.empty]
        if xa:
            write(pd.concat(xa, ignore_index=True), tdir, "retriever_robustness__gold_all",
                  caption="Cross-lingual retrieval vs BM25 on all parallel cal+test rows (gold_filter=all)")
    if pn_parts:
        pn_parts.append(PN.compute_joint({m: v[0] for m, v in per_model.items()}, args.alphas, args.risk, args.n_boot,
                                         args.seed, getattr(args, "items", None), results, Path(args.data),
                                         Path(args.hits_dir), out / "judge_check.csv"))
        PN.write_tables(pn_parts, tdir)
    if per_model:
        primary = next(iter(per_model))
        print(judge.export(per_model[primary][0], out / "judge_check.csv", per_lang=100, seed=args.seed))
    ja = judge.agreement(out / "judge_check.csv")
    if not ja.empty:
        write(ja, tdir, "judge_agreement")
    if r3_frames:
        R3.run_A_C(r3_frames, results, tdir, out / "judge_check.csv", getattr(args, "n_boot_10k", R2.N_BOOT_10K),
                   args.n_boot, args.seed)
        if getattr(args, "referee3_refit", False):
            R3.run_B(r3_frames, tdir, out / "cache", R3.N_SEEDS, R3.N_REPS, args.seed)
    (out / "findings_draft.md").write_text(_draft(T, per_model, out, manifest))
    manifest["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    if not args.strict_match and S14.available(results):  # 14B: matched 313 rows/lang only (DECISIONS #22)
        print("size trend on matched gold-ok cal+test rows (1.5B, 7B, 8B, 14B)")
        S14.run(results, Path(args.data), out, args.n_boot, getattr(args, "n_boot_10k", S14.N_BOOT_DIFF), args.seed)
    elif not args.strict_match:
        print(f"WARNING: no Qwen2.5-14B outputs under {results}; the 14B size-trend tables were NOT rebuilt "
              "(the paper's size check cites them; unpack the release archive to include them)")
    if per_model and not args.strict_match and not getattr(args, "no_strict", False):
        _strict_pass(args, out)
    print(f"done -> {out}")
    return manifest


def _strict_pass(args, out: Path):
    """REVIEW.md item 5: every table again with strict In-Accuracy (no transliteration, no English aliases) into
    {out}/strict, then tables/strict_vs_robust.csv."""
    import shutil
    sout = out / "strict"
    (sout / "cache").mkdir(parents=True, exist_ok=True)
    for f in (out / "cache").glob("emb_*.npz"):  # reuse the cross-lingual encoder cache
        if not (sout / "cache" / f.name).exists():
            shutil.copy(f, sout / "cache" / f.name)
    print(f"strict pass -> {sout}")
    run(argparse.Namespace(**{**vars(args), "out": str(sout), "strict_match": True, "no_en_aliases": True,
                              "no_strict": True}))
    evaluate.configure(script_robust=True, accept_en_aliases=not args.no_en_aliases)
    SM.write_table(out / "tables", sout / "tables", out / "tables")


def _gold_robustness(items, args) -> dict:
    """Robustness check: key tables recomputed on ALL rows (gold_filter=all), suffix __gold_all."""
    acc, cls, rq1, st_, ba_ = [], [], [], [], []
    for model, df, hidden in items:
        print(f"[{model}] robustness: gold_filter=all")
        df, _ = _xling(df, None if args.embed_model in (None, "none") else args.embed_model,
                       Path(args.out) / "cache" / f"emb_{model.replace('/', '_')}.npz")
        tag = lambda t: t.assign(model=model, gold_filter="all") if not t.empty else t  # noqa: E731
        acc.append(tag(X.accuracy_table(df, args.n_boot)))
        if "label" not in df or df["label"].isna().all():
            continue
        df, info = score_all(df, hidden, args.seed, ablations=False)
        cls.append(tag(X.class_table(df)))
        rq1.append(tag(X.rq1_auc(df, args.n_boot)))
        st_.append(tag(X.settings_table(df, info, args.alphas, args.risk)[0]))
        ba_.append(tag(X.budget_curves(df, args.n_boot)[1]))
    cat = lambda ts: pd.concat([t for t in ts if not t.empty], ignore_index=True) if any(not t.empty for t in ts) else pd.DataFrame()  # noqa: E731
    return {f"{k}__gold_all": cat(v) for k, v in dict(accuracy=acc, gain_classes=cls, rq1_auc=rq1, settings=st_,
                                                       budget_auc=ba_).items()}


def _paper_view(name: str, t: pd.DataFrame, per_model: dict) -> pd.DataFrame | None:
    """Compact LaTeX views (primary model) for the main tables; None = write the full table."""
    if not per_model or "model" not in t:
        return None
    t = t[t.model == next(iter(per_model))]
    langs = [l for l in LANG_ORDER if l in set(t.get("lang", []))]
    if name.endswith("__gold_all"):
        return None
    if name == "rq1_auc":
        g = t[t.target == "helps"].assign(v=lambda d: [ci_str(a, b, c, 2) for a, b, c in zip(d.auc, d.lo, d.hi)])
        g = g[~g.method.str.contains("_no_|_gbt|_cbw|twopart")]
        p = g.pivot(index="method", columns="lang", values="v").reindex(columns=langs)
        return p.rename(index=label).reset_index()
    if name == "budget_auc":
        g = t.assign(v=lambda d: [ci_str(a, b, c, 3) for a, b, c in zip(d.auc, d.lo, d.hi)])
        g = g[~g.method.str.contains("_no_|_cbw|twopart")]
        return g.pivot(index="method", columns="lang", values="v").reindex(columns=langs).rename(index=label).reset_index()
    if name == "settings":
        g = t[(t.alpha == 0.2) & ~t.setting.str.contains(":|twopart")]
        g = g.assign(v=lambda d: [f"{a:.3f} / {b:.2f} / {c:.2f}" for a, b, c in zip(d.acc_in, d.budget, d.fnr)])
        return g.pivot(index="setting", columns="lang", values="v").reindex(columns=langs).reset_index()
    return None


def _draft(T: dict, per_model: dict, out: Path, manifest: dict) -> str:
    L = ["# Findings draft (auto-generated by analysis/make_all.py — curate into FINDINGS.md)", ""]
    if manifest.get("synthetic"):
        L += ["**SYNTHETIC DATA — pipeline check only, not results.**", ""]
    L += [f"Gold filter: {manifest['args'].get('gold_filter')} (robustness on all rows: tables/*__gold_all.csv; "
          f"rows kept: tables/gold_counts.csv)", ""]
    L += [f"Matching: {manifest.get('match_options')} (see analysis/DECISIONS.md #5; strict vs robust in tables/script_diagnostic.csv)", ""]
    if manifest.get("normalizer_fallback"):
        L += ["WARNING: src/loaders.normalize_answer missing; TODO fallback normaliser used.", ""]
    for model, mi in manifest["models"].items():
        L.append(f"- {model}: {mi['n_rows']} rows, langs {mi['langs']}, probe langs {mi['hidden_langs']}, "
                 f"split fallback rows {mi['split_fallback_rows']}, features {mi.get('feature_families')}")
    if not per_model:
        return "\n".join(L + ["", "No gain labels (rag pass missing) — nothing else to report."])
    primary = next(iter(per_model))
    tp = out / "tables"
    r = T["rq1_auc"]
    r = r[(r.model == primary) & (r.target == "helps")]
    L += ["", f"## RQ1 — ROC-AUC for 'retrieval helps' ({primary}; {tp / 'rq1_auc.csv'})"]
    for m in ("max_entropy", "mean_entropy", "perplexity", "probe_en", "probe_inlang", "xling_disagree", "gate_en", "gate_lang"):
        g = r[r.method == m]
        if not g.empty:
            L.append(f"- {label(m)}: " + "; ".join(f"{x.lang} {ci_str(x.auc, x.lo, x.hi, 3)} (n={x.n})" for x in g.itertuples()))
    s = T["settings"]
    s = s[(s.model == primary)]
    L += ["", f"## RQ2/RQ3 — transfer settings, test split ({tp / 'settings.csv'}); acc / budget / realized missed-gain rate"]
    for a in sorted(s.alpha.unique()):
        L.append(f"- α={a}:")
        for st in ("never", "always", "en_only", "en_gate+lang_thr", "full_lang", "pooled+mondrian", "pooled+global", "oracle"):
            g = s[(s.alpha == a) & (s.setting == st)]
            if not g.empty:
                L.append(f"  - {st}: " + "; ".join(f"{x.lang} {x.acc_in:.3f}/{x.budget:.2f}/{x.fnr:.2f}" for x in g.itertuples()))
    b = T["budget_auc"]
    b = b[(b.model == primary)]
    L += ["", f"## Budget-curve AUC ({tp / 'budget_auc.csv'})"]
    for m in ("oracle", "gate_lang", "gate_en", "gate_pooled", "max_entropy", "probe_en", "random"):
        g = b[b.method == m]
        if not g.empty:
            L.append(f"- {label(m)}: " + "; ".join(f"{x.lang} {ci_str(x.auc, x.lo, x.hi, 3)}" for x in g.itertuples()))
    p = T["paired_tests"]
    if not p.empty:
        p = p[(p.model == primary) & (p.alpha == 0.2)]
        L += ["", f"## Paired tests at α=0.2 ({tp / 'paired_tests.csv'})"]
        L += [f"- {x.lang}: {x.a} vs {x.b}: Δacc {x.acc_diff:+.3f} [{x.acc_lo:+.3f}, {x.acc_hi:+.3f}], McNemar p={x.mcnemar_p:.3g}, "
              f"Δbudget {x.budget_diff:+.2f}" for x in p.itertuples()]
    L += _draft_extra(T, tp)
    return "\n".join(L) + "\n"


def _draft_extra(T: dict, tp: Path) -> list[str]:
    """Day-2 additions: online-baseline paired tests, family ablations with cost, two-part gate, size trend."""
    L = []
    bt = T.get("baseline_tests", pd.DataFrame())
    if not bt.empty:
        L += ["", f"## FLARE / DRAGIN paired tests, common ids ({tp / 'baseline_tests.csv'}); Δacc = baseline − comparator"]
        L += [f"- {x.model} {x.lang} {x.baseline} vs {x.comparator}: {x.baseline_acc:.3f} vs {x.comparator_acc:.3f}, "
              f"Δ {x.acc_diff:+.3f} [{x.acc_lo:+.3f}, {x.acc_hi:+.3f}], McNemar p={x.mcnemar_p:.3g}; retr rate "
              f"{x.baseline_retr_rate:.2f} vs {x.comparator_retr_rate:.2f}; LM calls {x.baseline_lm_calls:.2f} vs "
              f"{x.comparator_lm_calls:.2f} (n={x.n})" for x in bt.itertuples()]
    ab = T.get("ablations", pd.DataFrame())
    if not ab.empty:
        g = ab[(ab.base == "gate_lang") & ab.dropped.isin(["(none)", "bm25", "question", "bm25+question", "logit", "probe", "xling"])]
        L += ["", f"## Per-language gate, family dropped: ROC-AUC helps / budget AUC, test ({tp / 'ablations.csv'})"]
        for (m, l), h in g.groupby(["model", "lang"], sort=False):
            L.append(f"- {m} {l}: " + "; ".join(f"{x.dropped} {x.roc_auc:.3f}/{x.budget_auc:.3f}" for x in h.itertuples()))
    tw = T.get("twopart_gate", pd.DataFrame())
    if not tw.empty:
        L += ["", f"## EXPLORATORY two-part gate: AUC on cal+test rows ({tp / 'twopart_gate.csv'})"]
        for (m, l), h in tw[tw.score != "independence_check"].groupby(["model", "lang"], sort=False):
            L.append(f"- {m} {l}: " + "; ".join(f"{x.score}→{x.target} {x.auc:.3f} [{x.lo:.3f}, {x.hi:.3f}]" for x in h.itertuples()))
    st = T.get("size_trend", pd.DataFrame())
    if not st.empty:
        L += ["", f"## Size trend ({tp / 'size_trend.csv'})"]
        for x in st.to_dict("records"):
            L.append(f"- {x['model']} {x['lang']}: cb {x.get('cb_in_acc', np.nan):.3f}, RAG {x.get('rag_in_acc', np.nan):.3f}, "
                     f"helps {x.get('helps', np.nan):.3f}, max-ent AUC gain {x.get('maxent_auc_gain', np.nan):.3f} vs cb-wrong "
                     f"{x.get('maxent_auc_cbw', np.nan):.3f}, full_lang missed-gain @α=.2 {x.get('full_lang_fnr_a0.2', np.nan):.3f}")
    return L


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="analysis")
    ap.add_argument("--alphas", type=float, nargs="+", default=list(X.ALPHAS))
    ap.add_argument("--risk", choices=["fnr", "miss"], default="fnr")
    ap.add_argument("--label-metric", choices=["in_acc", "f1", "em"], default="in_acc")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--reps", type=int, default=50, help="resamples per label budget in the sweep")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--embed-model", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                    help="CPU sentence encoder for cross-lingual agreement (DECISIONS #7); 'none' = string match only")
    ap.add_argument("--no-ablations", action="store_true")
    ap.add_argument("--no-consistency", action="store_true",
                    help="ignore consistency.jsonl (e.g. while the consistency pass is still writing)")
    ap.add_argument("--gold-filter", choices=["ok", "all"], default="ok",
                    help="ok: native rows + parallel rows with gold_flag=ok (DECISIONS #6); all: every row")
    ap.add_argument("--no-gold-robustness", action="store_true", help="skip the gold_filter=all robustness tables")
    ap.add_argument("--strict-match", action="store_true", help="disable script-robust (transliteration) matching")
    ap.add_argument("--no-en-aliases", action="store_true", help="do not accept answers_en as gold for Indic rows")
    ap.add_argument("--no-strict", action="store_true",
                    help="skip the strict-matching re-run into {out}/strict (REVIEW.md item 5)")
    ap.add_argument("--resplits", type=int, default=G.REPS, help="random cal/test re-splits for tables/guarantee_resplit.csv")
    ap.add_argument("--n-boot-10k", type=int, default=R2.N_BOOT_10K,
                    help="resamples for tables/rq1_diff_all.csv and tables/pvalues_10k.csv (review round 2)")
    ap.add_argument("--no-review2", action="store_true", help="skip analysis/review2.py tables")
    ap.add_argument("--no-referee", action="store_true", help="skip analysis/referee.py tables")
    ap.add_argument("--no-panel", action="store_true", help="skip analysis/panel.py tables (PANEL_REVIEW.md 11-18, 22)")
    PN.add_args(ap)
    ap.add_argument("--referee3-refit", action="store_true",
                    help="also run analysis/referee3.py part B (50 fold seeds + 200 refit-bootstrap replicates; "
                         "about 50 min per model) -> tables/lag_vs_maxent_seeds.csv")
    ap.add_argument("--hits-dir", default="results/cache/bm25",
                    help="cached BM25 hits {lang}.jsonl rows {id, hits:[{docid,title,text,score}]} for llm_independent")
    ap.add_argument("--no-adaptive-rag", dest="adaptive_rag", action="store_false",
                    help="skip the Adaptive-RAG baseline (default: run it; CPU multilingual-e5-small encoder, no LLM)")
    np.seterr(all="ignore")
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
