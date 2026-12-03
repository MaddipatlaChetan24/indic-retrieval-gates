"""Tests for the REVIEW.md additions: re-split guarantee check, RQ1 confound tables, strict-vs-robust, F1/EM, latency."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from analysis import cost_metrics as CM
from analysis import experiments as X
from analysis import guarantee as G
from analysis import rq1_confound as RC
from analysis import strict as SM
from analysis import synthetic
from analysis.load import build_frame
from analysis.scoring import score_all


@pytest.fixture(scope="module")
def scored(tmp_path_factory):
    root = tmp_path_factory.mktemp("syn_rev")
    synthetic.make(root, n=300)
    df, hidden = build_frame(root / "results", root / "processed", "qwen2.5-7b")
    df, info = score_all(df, hidden, ablations=False)
    return root, df, info


def test_resplit_original_split_matches_settings(scored):
    _, df, info = scored
    t = G.resplit_table(df, reps=30)
    st, _ = X.settings_table(df, info)
    m = t.merge(st, on=["lang", "alpha", "setting"])
    assert len(m) == len(t) and len(t) > 0
    assert np.allclose(m.orig_split_fnr, m.fnr, equal_nan=True)
    assert np.allclose(m.orig_split_budget, m.budget)
    assert np.allclose(m.orig_split_acc, m.acc_in)
    assert (t.n_resplits == 30).all()
    assert t.frac_fnr_le_alpha.between(0, 1).all()
    assert {s for s, _, _ in G.SETTINGS} == set(t.setting)


def test_resplit_crc_holds_in_expectation():
    # random scores, many calibration positives: CRC's mean realised miss rate must be <= alpha (+ MC noise)
    rng = np.random.default_rng(1)
    n = 600
    rows = []
    for l in ("en", "hi"):
        helps = rng.random(n) < 0.4
        s = rng.normal(size=n) + helps
        rows.append(pd.DataFrame(dict(lang=l, split=np.where(np.arange(n) < n // 2, "cal", "test"), label="useless",
                                      helps=helps.astype(float), cb_in_acc=0.0, rag_in_acc=helps.astype(float),
                                      **{f"score__{k}": s for k in ("gate_lang", "gate_en", "gate_pooled", "max_entropy")})))
    t = G.resplit_table(pd.concat(rows, ignore_index=True), reps=200)
    lang = t[t.threshold == "lang"]
    assert (lang.fnr_mean <= lang.alpha + 0.01).all(), lang[["lang", "alpha", "setting", "fnr_mean"]]
    assert (lang.fnr_mean >= lang.alpha - 0.05).all()  # and not trivially conservative


def test_counts_table():
    s = pd.DataFrame(dict(model=["a"] * 4, lang=["en", "hi", "en", "hi"], alpha=[0.1, 0.1, 0.2, 0.2],
                          setting=["full_lang"] * 4, fnr=[0.05, 0.12, 0.2, 0.3], budget=0.5, acc_in=0.3))
    c = G.counts_table(s)
    r = c.iloc[0]
    assert (r.n_cells, r.single_split_within, r.single_split_within_indic, r.n_cells_indic) == (4, 2, 0, 2)


def test_fast_auc_matches_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = rng.integers(0, 5, 200).astype(float)  # many ties
    assert np.isclose(RC.fast_auc(y, s), roc_auc_score(y, s))
    assert np.isnan(RC.fast_auc(np.ones(5), np.arange(5)))


def test_item_key():
    assert RC.item_key("hi-par-0007", "hi") == RC.item_key("en-par-0007", "en") == "par-0007"
    assert RC.item_key("syn-te-0001", "te") == "syn-0001"


def test_rq1_diff_and_subsets(scored):
    _, df, _ = scored
    d = RC.diff_table(df, n_boot=50)
    assert set(d.subset) == {"all", "native", "parallel"}
    assert "en" not in set(d.lang)
    assert np.allclose(d["diff"], d.auc_lang - d.auc_en)
    par = d[d.subset == "parallel"]
    assert (par.bootstrap == "paired by parallel item").all() and (par.n_lang == par.n_en).all()
    r = X.rq1_auc(df, n_boot=10)
    me = r[(r.method == "max_entropy") & (r.target == "helps")].set_index("lang").auc
    a = d[(d.subset == "all") & (d.signal == "max_entropy") & (d.target == "helps")].set_index("lang")
    assert np.allclose(a.auc_lang, me[a.index]) and np.allclose(a.auc_en, me["en"])
    s = RC.by_subset_table(df, n_boot=20)
    g = s[(s.method == "gate_lang")]
    assert (g.rows == "cal+test").all()
    assert {"all", "native", "parallel"} == set(s.subset)


def test_f1_em_and_latency(scored):
    root, df, info = scored
    f = CM.f1_em_table(df, info, 0.2, n_boot=20)
    st, _ = X.settings_table(df, info, (0.2,))
    test = df[(df.split == "test") & df.label.notna()]
    for l, g in test.groupby("lang"):
        r = f[f.lang == l].set_index("method")
        assert np.isclose(r.loc["never", "in_acc"], g.cb_in_acc.mean())
        assert np.isclose(r.loc["always", "f1"], g.rag_f1.mean())
        assert np.isclose(r.loc["full_lang", "in_acc"], st[(st.lang == l) & (st.setting == "full_lang")].acc_in.iloc[0])
    lt = CM.latency_table(df, info, root / "results", "qwen2.5-7b", 0.2)
    t = lt[lt.id_set == "test"]
    for l, g in test.groupby("lang"):
        r = t[t.lang == l].set_index("method")
        assert np.isclose(r.loc["never", "latency_s"], g.cb_latency.mean())
        assert np.isclose(r.loc["always", "latency_s"], g.rag_latency.mean())  # synthetic: no search timing
        assert r.loc["full_lang", "latency_s"] >= r.loc["never", "latency_s"]


def test_strict_compare(tmp_path):
    for name, v in (("robust", 0.4), ("strict", 0.3)):
        d = tmp_path / name
        d.mkdir()
        pd.DataFrame(dict(model="m", lang=["en", "hi"], subset="all", n=10, helps=[v, v / 2], hurts=0.1, wasted=0.1,
                          useless=0.4)).to_csv(d / "gain_classes.csv", index=False)
        pd.DataFrame(dict(model="m", lang="hi", split="test", **{"pass": "cb"}, metric="in_acc", n=10, value=[v],
                          lo=0.0, hi=1.0)).to_csv(d / "accuracy.csv", index=False)
    t = SM.write_table(tmp_path / "robust", tmp_path / "strict", tmp_path / "out")
    h = t[(t.lang == "hi") & (t.quantity == "rate_helps")].iloc[0]
    assert np.isclose(h.strict_minus_robust, -0.05)
    assert ((t.lang == "hi") & (t.quantity == "cb_in_acc_test")).any()
    assert (tmp_path / "out" / "strict_vs_robust.csv").exists()
