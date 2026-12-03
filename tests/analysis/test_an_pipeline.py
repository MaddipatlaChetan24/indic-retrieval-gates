import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis import experiments as X
from analysis import make_all, synthetic
from analysis.load import build_frame
from analysis.scoring import score_all

CONTRACT = {"id", "lang", "model", "pass", "question", "answers", "answer", "tokens", "token_logprobs",
            "token_entropy", "latency_s", "n_retrieval_calls", "n_lm_calls"}
REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def syn(tmp_path_factory):
    root = tmp_path_factory.mktemp("syn")
    synthetic.make(root, n=500)
    return root


def _args(root, out, **kw):
    a = ["--results", str(root / "results"), "--data", str(root / "processed"), "--out", str(out),
         "--n-boot", "30", "--n-boot-10k", "40", "--reps", "5", "--embed-model", "none", "--no-adaptive-rag"]
    for k, v in kw.items():
        a += [f"--{k}", str(v)]
    return a


def test_synthetic_schema(syn):
    d = syn / "results" / "qwen2.5-7b" / "hi"
    for p in ("closed_book", "translated", "rag"):
        row = json.loads((d / f"{p}.jsonl").open().readline())
        assert CONTRACT <= set(row), (p, CONTRACT - set(row))
    assert "passages" in json.loads((d / "rag.jsonl").open().readline())
    n = sum(1 for _ in (d / "closed_book.jsonl").open())
    assert np.load(d / "hidden.npy").shape[0] == n


def test_synthetic_refuses_results_dir():
    with pytest.raises(SystemExit):
        synthetic.make(REPO / "results" / "_x", n=5)


def test_make_all_refuses_real_out_for_synthetic(syn):
    with pytest.raises(SystemExit):
        make_all.main(_args(syn, REPO / "analysis"))


def test_planted_effects_recovered(syn):
    df, hidden = build_frame(syn / "results", syn / "processed", "qwen2.5-7b")
    df, info = score_all(df, hidden)
    st, dec = X.settings_table(df, info)
    # Mondrian per-language thresholds: realized missed-gain rate near/below alpha on average over languages
    for a in X.ALPHAS:
        mond = st[(st.alpha == a) & (st.setting == "en_gate+lang_thr")].fnr.mean()
        assert mond <= a + 0.08, (a, mond)
    # en-only threshold under-retrieves in overconfident (Indic) languages
    s = st[(st.alpha == 0.2) & (st.lang != "en")]
    en_only = s[s.setting == "en_thr:max_entropy"].fnr.mean()
    per_lang = s[s.setting == "lang_thr:max_entropy"].fnr.mean()
    assert en_only > per_lang
    r = X.rq1_auc(df, n_boot=20)
    me = r[(r.method == "max_entropy") & (r.target == "helps")].set_index("lang").auc
    assert me["en"] > me[["hi", "te", "ta"]].mean()
    assert set(info["feature_families"]) >= {"logit", "probe", "xling", "question"}
    # DECISIONS.md #3: xling undefined for English; English-only fits exclude it
    assert df.loc[df.lang == "en", "xling_disagree"].isna().all()
    assert "xling" not in info["families_by_method"]["gate_en"]
    assert (df.is_english == (df.lang == "en")).all()


def test_twopart_and_families(syn):
    df, hidden = build_frame(syn / "results", syn / "processed", "qwen2.5-7b")
    df, info = score_all(df, hidden, ablations=True)
    from src.gate import FAMILIES, FAMILY_COST
    assert set(FAMILIES) == set(FAMILY_COST)
    assert not set(FAMILIES["bm25"]) & set(FAMILIES["question"])
    assert "ans_in_top5" not in sum(FAMILIES.values(), [])  # target only, never a feature
    assert "score__twopart_lang" in df
    s = df["score__twopart_lang"]
    assert ((s >= 0) & (s <= 1)).all()
    assert np.allclose(s, df["tp_cbw"] * df["tp_ragright"])
    st, dec = X.settings_table(df, info)
    assert "twopart_lang" in set(st.setting)
    pt = X.paired_tests(dec, n_boot=20)
    assert {("twopart_lang", "full_lang"), ("twopart_lang", "lang_thr:max_entropy")} <= set(zip(pt.a, pt.b))
    tp = X.twopart_components(df, n_boot=20)
    assert {"tp_cbw", "tp_ragright", "twopart_lang"} <= set(tp.score)


def test_baseline_tests_matched_budget():
    rng = np.random.default_rng(0)
    n = 40
    df = pd.DataFrame(dict(id=[f"q{i}" for i in range(n)], lang="hi", split="test", label="useless",
                           cb_in_acc=rng.integers(0, 2, n).astype(float), rag_in_acc=rng.integers(0, 2, n).astype(float),
                           answers=[["x"]] * n, answers_en=[[]] * n, score__max_entropy=rng.random(n)))
    df["helps"] = ((df.cb_in_acc == 0) & (df.rag_in_acc == 1)).astype(float)
    brows = {("hi", "flare"): [dict(id=f"q{i}", answer="x" if i % 2 else "y", answers=["x"],
                                    n_retrieval_calls=int(i < 10), n_lm_calls=2) for i in range(n)]}
    t = X.baseline_tests(df, brows, {}, {}, 0.2, n_boot=50)
    me = t[t.comparator == "max_entropy@matched_budget"].iloc[0]
    assert me.comparator_retr_rate == me.baseline_retr_rate == 0.25
    assert me.baseline_acc == 0.5
    al = t[t.comparator == "always_rag"].iloc[0]
    assert np.isclose(al.comparator_acc, df.rag_in_acc.mean())


def test_offline_baselines(syn):
    from analysis import offline_baselines as OB
    df, hidden = build_frame(syn / "results", syn / "processed", "qwen2.5-7b")
    df, info = score_all(df, hidden, ablations=False)
    df, _ = OB.add_scores(df, None)
    t = OB.table(df, info)
    assert {"acc_tuned_en:max_entropy", "acc_tuned_lang:max_entropy", "global_crc:gate_pooled",
            "global_ltt:gate_pooled", "base_llm_independent:p>0.5"} <= set(t.method)


def test_make_all_full(syn, tmp_path):
    out = tmp_path / "out"
    m = make_all.run(argparse.Namespace(
        results=str(syn / "results"), data=str(syn / "processed"), out=str(out), alphas=[0.1, 0.2, 0.3], risk="fnr",
        label_metric="in_acc", n_boot=30, reps=5, seed=13, embed_model=None, no_ablations=False,
        hits_dir=str(syn / "nohits"), adaptive_rag=False,
        strict_match=False, no_en_aliases=False, resplits=20, n_boot_10k=40,
        gold_filter="ok", no_gold_robustness=False))
    assert m["synthetic"]
    for t in ("guarantee_resplit", "guarantee_counts", "rq1_diff", "rq1_by_subset", "f1_em", "latency",
              "strict_vs_robust", "rq1_diff_all", "rq1_diff_summary", "guarantee_shift", "guarantee_shift_counts",
              "pvalues_10k", "accuracy_by_subset", "rq1_decomposition", "holm_summary", "equivalence",
              "rq2_resplit_diff", "policy_ranking", "guarantee_shift_matched", "answer_length",
              "probe_targets"):  # dedup_sensitivity: real ids only
        assert (out / "tables" / f"{t}.csv").exists(), t
        assert (out / "tables" / f"{t}.tex").exists(), t
    assert "p_boot_holm" in pd.read_csv(out / "tables" / "rq1_diff_all.csv")
    assert (out / "strict" / "tables" / "settings.csv").exists()
    assert json.loads((out / "strict" / "manifest.json").read_text())["args"]["strict_match"]
    for t in ("accuracy", "rq1_auc", "settings", "label_sweep", "budget_curves", "budget_auc", "ablations",
              "paired_tests", "paired_auc_tests", "size_trend", "gain_classes", "online_baselines", "ece",
              "offline_baselines", "script_diagnostic", "gold_counts", "rq1_auc__gold_all", "settings__gold_all"):
        assert (out / "tables" / f"{t}.csv").exists(), t
        assert (out / "tables" / f"{t}.tex").exists(), t
    for f in ("budget_curves", "rq1_auc", "conformal_alpha", "label_sweep", "gain_classes"):
        assert (out / "figures" / f"{f}__qwen2.5-7b.pdf").exists(), f
    j = pd.read_csv(out / "judge_check.csv")
    assert j.groupby("lang").size().eq(100).all()
    assert set(j.stratum) <= {"main", "robust_only"} and (j.weight >= 1).all()
    size = pd.read_csv(out / "tables" / "size_trend.csv")
    assert set(size.model) == {"qwen2.5-7b", "qwen2.5-1.5b"}
    assert {"cb_in_acc", "rag_in_acc", "helps", "maxent_auc_gain", "maxent_auc_cbw", "full_lang_fnr_a0.2"} <= set(size)
    sw = pd.read_csv(out / "tables" / "label_sweep.csv")
    assert set(sw.k) == {50, 100, 200, 500}
    assert "frac_reps_fnr_le_alpha" not in sw
    abl = pd.read_csv(out / "tables" / "ablations.csv")
    assert {"bm25", "question", "bm25+question"} <= set(abl.dropped) or "bm25" not in set(abl.dropped)
    st = pd.read_csv(out / "tables" / "settings.csv")
    assert "search_calls" in st
    assert "SYNTHETIC" in (out / "findings_draft.md").read_text()
    # judge file with labels is never overwritten
    j.loc[0, "human_correct"] = 1
    j.to_csv(out / "judge_check.csv", index=False)
    from analysis import judge
    assert "kept" in judge.export(pd.DataFrame(), out / "judge_check.csv")


def test_make_all_pilot_missing_passes(tmp_path):
    """Pilot shape: 50 q/lang, one model, te without translated pass; plus a model with closed_book only."""
    root = tmp_path / "pilot"
    synthetic.make(root, n=50, models=("qwen2.5-7b",), drop_translated=("te",))
    cb_only = root / "results" / "llama3.1-8b" / "hi"
    cb_only.mkdir(parents=True)
    (cb_only / "closed_book.jsonl").write_text((root / "results" / "qwen2.5-7b" / "hi" / "closed_book.jsonl").read_text())
    out = tmp_path / "out"
    make_all.main(_args(root, out))
    assert (out / "tables" / "settings.csv").exists()
    acc = pd.read_csv(out / "tables" / "accuracy.csv")
    assert "llama3.1-8b" in set(acc.model)


def test_make_all_empty(tmp_path):
    (tmp_path / "results").mkdir()
    make_all.main(["--results", str(tmp_path / "results"), "--out", str(tmp_path / "o"), "--no-adaptive-rag"])
    assert (tmp_path / "o" / "manifest.json").exists()


def test_gold_filter(tmp_path):
    from analysis.load import filter_gold, gold_counts
    root = tmp_path / "g"
    synthetic.make(root, n=60, models=("qwen2.5-7b",))
    # flag some parallel rows
    p = root / "processed" / "hi.jsonl"
    rows = [json.loads(l) for l in p.open()]
    for i, r in enumerate(rows):
        r["gold_flag"] = ("ok" if i % 3 else "wrong") if r["subset"] == "parallel" else ("ambiguous" if i == 0 else "unreviewed")
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    df, hidden = build_frame(root / "results", root / "processed", "qwen2.5-7b")
    with pytest.warns(UserWarning, match="gold_flag absent"):
        f, h = filter_gold(df, hidden, "ok")
    hi = f[f.lang == "hi"]
    assert set(hi.gold_flag) <= {"ok", "unreviewed"} and (hi[hi.gold_flag == "unreviewed"].subset == "native").all()
    # languages without the gold_flag field are kept entirely (with a warning)
    assert (f.lang == "en").sum() == (df.lang == "en").sum()
    assert (hi.gold_flag == "ok").sum() > 0 and len(hi) < (df.lang == "hi").sum()
    # hidden rows stay aligned with the filtered frame
    for l in h:
        assert len(h[l]) == (f.lang == l).sum()
        H = hidden[l][[i for i, k in enumerate(df[df.lang == l].id) if k in set(f.id)]]
        np.testing.assert_array_equal(h[l], H)
    f2, _ = filter_gold(df, hidden, "all")
    assert len(f2) == len(df)
    c = gold_counts(df)
    assert c.n.sum() == len(df) and c.kept_ok.sum() == len(f)


def test_adaptive_rag_table(syn):
    df, hidden = build_frame(syn / "results", syn / "processed", "qwen2.5-7b")
    df, info = score_all(df, hidden, ablations=False)
    df["score__base_adaptive_rag"] = df["score__max_entropy"]  # stand-in score: no encoder in tests
    t = X.adaptive_rag_table(df, 0.2, n_boot=20)
    assert set(t.lang) == set(df.lang)
    assert np.allclose(t.budget_auc_diff_vs_max_entropy, 0) and (t.diff_p_boot == 1).all()
    assert {"auc_helps", "auc_cbw", "acc_in", "budget", "fnr", "budget_auc"} <= set(t)
