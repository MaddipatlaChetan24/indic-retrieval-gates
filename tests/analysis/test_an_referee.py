"""Tests for analysis/referee.py (referee-report analyses)."""
import numpy as np
import pandas as pd
import pytest

from analysis import experiments as X
from analysis import guarantee as G
from analysis import referee as R
from analysis import synthetic
from analysis.load import build_frame
from analysis.rq1_confound import fast_auc
from analysis.scoring import score_all


@pytest.fixture(scope="module")
def scored(tmp_path_factory):
    root = tmp_path_factory.mktemp("syn_ref")
    synthetic.make(root, n=300)
    df, hidden = build_frame(root / "results", root / "processed", "qwen2.5-7b")
    df, info = score_all(df, hidden, ablations=False)
    return df, info


def test_holm_by_hand():
    p = np.array([0.01, 0.04, 0.03, np.nan, 0.5])
    # sorted .01,.03,.04,.5 (m=4): 4*.01=.04, 3*.03=.09, 2*.04=.08 -> .09 (monotone), 1*.5=.5
    assert np.allclose(R.holm(p), [0.04, 0.09, 0.09, np.nan, 0.5], equal_nan=True)


def test_masked_boot_auc_matches_subset_auc():
    rng = np.random.default_rng(1)
    n = 90
    s = np.round(rng.normal(size=n), 1)
    pos = rng.random(n) < 0.3
    neg = ~pos & (rng.random(n) < 0.5)
    idx = rng.integers(0, n, (20, n))
    v = R._boot_auc_masked(pos, neg, s, idx)
    ref = []
    for i in idx:
        m = pos[i] | neg[i]
        ref.append(fast_auc(pos[i][m].astype(float), s[i][m]))
    assert np.allclose(v, ref, equal_nan=True)


def test_decomposition_mixture_identity(scored):
    df, _ = scored
    t = R.rq1_decomposition(df, 50)
    assert len(t) and set(t.subset) == {"all", "native", "parallel"}
    ok = t.dropna(subset=["auc_within_err", "auc_helps_vs_correct"])
    mix = ok.w_correct * ok.auc_helps_vs_correct + (1 - ok.w_correct) * ok.auc_within_err
    assert np.allclose(mix, ok.auc_all)  # AUC over all negatives = share-weighted mix of the two components
    ind = t[(t.lang != "en") & t.diff_all.notna()]
    assert np.allclose(ind.diff_std + ind.composition_part, ind.diff_all)


def test_resplit_draws_match_guarantee_table(scored):
    df, _ = scored
    reps = 15
    draws = R.resplit_draws(df, (0.2,), reps, 13, "fnr", G.SETTINGS)
    t = G.resplit_table(df, (0.2,), reps, 13, "fnr")
    for x in t.itertuples():
        v = draws[(x.setting, x.lang, 0.2)]
        assert np.isclose(v[:, 2].mean(), x.acc_mean) and np.isclose(v[:, 1].mean(), x.budget_mean)
    d = R.rq2_resplit_diff(draws)
    r = d[(d.a == "en_gate+lang_thr") & (d.b == "en_only")].iloc[0]
    A, B = draws[("en_gate+lang_thr", r.lang, 0.2)], draws[("en_only", r.lang, 0.2)]
    assert np.isclose(r.acc_diff_mean, (A[:, 2] - B[:, 2]).mean())
    pr = R.policy_ranking({"qwen2.5-7b": draws}, None)
    cell = pr[(pr.scope == "cell") & pr.compliant]
    assert (cell.fnr_mean <= 0.2 + 1e-9).all() and cell.rank_among_compliant.notna().all()


def test_shift_matched_budget_and_mondrian(scored):
    df, _ = scored
    t = R.shift_matched(df, (0.2,))
    own = t[(t.setting == "full_lang") & (t.rows == "nontrain") & (t.direction == "native->parallel")]
    mat = t[(t.setting == "lang_thr:max_entropy@budget_of:full_lang") & (t.rows == "nontrain")
            & (t.direction == "native->parallel")]
    m = own.merge(mat, on="lang")
    assert len(m) and np.allclose(m.budget_x, m.budget_y, atol=1 / m.n_test_x.min())
    ms = R.mondrian_source(df, (0.2,), reps=5)
    assert set(ms.calibration) == {"lang", "lang_x_source"} and set(ms.test_source) == {"native", "parallel"}
    assert set(ms.rows) == {"original split", "resplits"}


def test_equivalence_and_answer_length(scored):
    df, info = scored
    _, dec = X.settings_table(df, info, (0.2,), "fnr")
    e = R.equivalence(df, dec, 50)
    assert {"budget_auc", "acc@LAG_budget(alpha=0.2)"} <= set(e.quantity)
    assert ((e.lo90 >= e.lo95 - 1e-12) & (e.hi90 <= e.hi95 + 1e-12)).all()
    assert R.gold_len(["New Delhi", "Delhi"]) == 1 and R.gold_len(["xx yy zz"]) == 3
    a = R.answer_length(df, 30, n_boot_diff=30)
    assert {"by_length", "sensitivity"} == set(a.part)
    p = R.probe_targets(df, 30)
    assert set(p.trained_on) <= {"helps", "cb_wrong"}


def test_retriever_robustness_identity_and_skip(tmp_path_factory):
    import shutil
    root = tmp_path_factory.mktemp("syn_ret")
    synthetic.make(root, n=200)
    df, hidden = build_frame(root / "results", root / "processed", "qwen2.5-7b")
    df, info = score_all(df, hidden, ablations=False)
    res = root / "results" / "qwen2.5-7b"
    langs = sorted(p.name for p in res.iterdir() if (p / "rag.jsonl").exists())
    for l in langs:
        shutil.copy(res / l / "rag.jsonl", res / l / "rag_dense.jsonl")
    t = R.retriever_robustness(df, root / "results", "qwen2.5-7b", n_boot=40)
    ok = t[t.status == "ok"]
    a, b = ok[ok.retriever == "bm25"].set_index("lang"), ok[ok.retriever == "rag_dense"].set_index("lang")
    for c in ("helps", "auc_helps_max_entropy", "full_lang_miss", "full_lang_budget", "full_lang_acc"):
        assert np.allclose(a[c], b[c], equal_nan=True), c  # identical answers -> identical numbers
    R.write_tables({"qwen2.5-7b": {"retriever_robustness": t.assign(model="qwen2.5-7b")}}, root / "tbl")
    assert (root / "tbl" / "retriever_robustness.csv").exists()
    for l in langs:  # English fallback: the English-index passes reuse English rag.jsonl
        if l != "en":
            shutil.copy(res / l / "rag.jsonl", res / l / "rag_xret.jsonl")
    tx = R.retriever_robustness(df, root / "results", "qwen2.5-7b", n_boot=40, passes=("rag_xret",))
    assert (tx.status == "ok").all() and "en" in set(tx.lang)
    (res / langs[0] / "rag_dense.jsonl").write_text("")
    t2 = R.retriever_robustness(df, root / "results", "qwen2.5-7b", n_boot=40)
    assert (t2[t2["pass"] == "rag_dense"].status.str.startswith("skipped")).all()


def test_judge_label_flips_by_hand(scored, tmp_path):
    df, _ = scored
    d = X.labelled(df)
    cb_wrong = d[d.cb_in_acc == 0].iloc[0]  # closed-book wrong; human says right -> label becomes wasted/hurts
    rag_row = d[(d.label == "helps")].iloc[0]  # helps; human says RAG wrong -> useless
    j = pd.DataFrame([dict(model="qwen2.5-7b", lang=cb_wrong.lang, id=cb_wrong.id, **{"pass": "closed_book"}, human_correct=1),
                      dict(model="qwen2.5-7b", lang=rag_row.lang, id=rag_row.id, **{"pass": "rag"}, human_correct=0),
                      dict(model="other", lang=rag_row.lang, id=rag_row.id, **{"pass": "rag"}, human_correct=0)])
    j.to_csv(tmp_path / "j.csv", index=False)
    t = R.judge_label_flips(df, tmp_path / "j.csv", "qwen2.5-7b")
    a = t[t.lang == "all"].iloc[0]
    assert a.n_labelled == 2 and a.n_correctness_disagree == 2 and a.n_label_flips_4class == 2
    assert a.helps_to_not == 1 + int(cb_wrong.label == "helps")


def test_answer_length_within(scored):
    from analysis.review2 import rq1_diff_all
    df, _ = scored
    t = R.answer_length_within(df, n_boot=200)
    a = t[t.part == "auc_diff"]
    assert "none" in set(a.cut) and set(a.cut) <= set(R.LEN_CUTS) and set(a.target) == {"within_err", "helps"}
    # cut 'none', target helps reproduces rq1_diff_all exactly (same draws -> same p)
    ref = rq1_diff_all(df, 200).query("target == 'helps' and subset in ['all', 'native']")
    m = a[(a.cut == "none") & (a.target == "helps")].merge(ref, on=["subset", "signal", "lang"], suffixes=("", "_r"))
    assert len(m) and np.allclose(m["diff"], m["diff_r"]) and np.allclose(m.p_boot, m.p_boot_r)
    # within-error point AUC = AUC on helps/useless rows only, by hand
    d = X.labelled(df)
    r = a[(a.cut == "none") & (a.target == "within_err") & (a.subset == "all") & (a.signal == "max_entropy")].iloc[0]
    g = d[(d.lang == r.lang) & d.score__max_entropy.notna() & d.label.isin(["helps", "useless"])]
    assert np.isclose(r.auc_lang, fast_auc(g.helps.to_numpy(float), g.score__max_entropy.to_numpy(float)))
    # cuts only remove rows
    n = a.groupby("cut").n_lang.sum().reindex(list(R.LEN_CUTS)).fillna(0)
    assert n.iloc[2] <= n.iloc[1] <= n.iloc[0]
    gate = t[t.part == "gate"]
    assert gate.full_lang_budget.between(0, 1).all()
    h = R.answer_length_within_holm(t.assign(model="qwen2.5-7b"))
    hh = h[h.part == "auc_diff"]
    assert (hh.p_boot_holm >= hh.p_boot - 1e-12).all()
