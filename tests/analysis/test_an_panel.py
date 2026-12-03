"""Tests for analysis/panel.py (PANEL_REVIEW.md items 11-18, 22)."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import binomtest

from analysis import panel as P
from analysis import synthetic
from analysis.experiments import labelled
from analysis.load import build_frame
from analysis.rq1_confound import fast_auc
from analysis.scoring import score_all
from src.baselines.global_conformal import ltt_threshold as ltt_ref
from src.conformal import crc_threshold


@pytest.fixture(scope="module")
def scored(tmp_path_factory):
    root = tmp_path_factory.mktemp("syn_panel")
    synthetic.make(root, n=200)
    df, hidden = build_frame(root / "results", root / "processed", "qwen2.5-7b")
    df, info = score_all(df, hidden, ablations=False)
    return df, hidden, info


def test_folds_partition_and_parallel_alignment(scored):
    df, _, _ = scored
    f = P.assign_folds(df)
    assert set(f) == set(range(P.K))
    keys = P.qkey(df)
    assert (pd.DataFrame(dict(k=keys, f=f)).groupby("k").f.nunique() == 1).all()  # a key is in one fold
    toy = pd.DataFrame(dict(id=["en-par-0001", "hi-par-0001", "en-nat-0001", "hi-nat-0001"],
                            subset=["parallel", "parallel", "native", "native"]))
    assert P.qkey(toy).tolist() == ["par-0001", "par-0001", "en-nat-0001", "hi-nat-0001"]


def test_crossfit_holds_out_every_row_once(scored):
    df, hidden, info = scored
    cf = P.crossfit(df, hidden, (0.2,))
    H = cf["held"]
    lab = labelled(df)
    assert len(H) == len(lab) and H.id.is_unique and set(H.id) == set(lab.id)
    ids, corr, ret = cf["decisions"][(0.2, "en", "full_lang")]
    assert len(ids) == (lab.lang == "en").sum()
    st, pr = P.crossfit_settings(df, {**cf, "fixed_info": info}, (0.2,), n_boot=50)
    a = st[(st.setting == "always")]
    assert np.allclose(a.budget, 1.0) and np.allclose(a.miss.fillna(0), 0.0)
    assert (st.acc_lo <= st.acc + 1e-9).all() and (st.acc <= st.acc_hi + 1e-9).all()
    ba = P.crossfit_budget_auc(df, cf, n_boot=20)
    assert {"gate_lang", "oracle", "random"} <= set(ba.method)


def test_boot_auc_matches_fast_auc():
    rng = np.random.default_rng(3)
    s = rng.normal(size=120)
    y = rng.random(120) < 0.3
    assert np.isclose(P.auc_pt(y, ~y, s), fast_auc(y.astype(float), s))


def test_ltt_vectorised_equals_reference():
    rng = np.random.default_rng(5)
    for _ in range(30):
        s = rng.normal(size=150)
        h = rng.random(150) < 0.3
        for a in (0.1, 0.2, 0.3):
            assert P.ltt_threshold(s, h, a, 0.1) == ltt_ref(s, h, a, 0.1, "fnr")


def test_ltt_not_above_crc():
    rng = np.random.default_rng(7)
    s, h = rng.normal(size=200), rng.random(200) < 0.3
    assert P.ltt_threshold(s, h, 0.2, 0.1) <= crc_threshold(s, h, 0.2)


def test_weighted_crc_equal_weights_is_crc():
    rng = np.random.default_rng(9)
    for _ in range(20):
        s, h = rng.normal(size=100), rng.random(100) < 0.4
        for a in (0.1, 0.2, 0.3):
            assert P.weighted_crc_threshold(s, h, np.ones(100), 1.0, a) == crc_threshold(s, h, a)


def test_clopper_pearson_matches_scipy():
    for k, n in ((0, 10), (3, 21), (7, 7), (5, 40)):
        ci = binomtest(k, n).proportion_ci(0.95, method="exact")
        assert np.allclose(P.clopper_pearson(k, n), (ci.low, ci.high))


def test_nested_and_ltt_tables_run(scored):
    df, _, _ = scored
    t = P.nested_resplit(df, (0.2,), outer=4, inner=3, point_reps=3)
    assert set(t.verdict) <= {"meets", "fails", "inconclusive"}
    lt = P.ltt_table(df, (0.2,), reps=5)
    assert set(lt.method) == {"crc", "ltt"}
    assert (lt[lt.method == "crc"].budget_cost_vs_crc == 0).all()


def test_disattenuation_formula():
    # AUC_obs - .5 = (A - .5)(1 - e_n - e_p): simulate with class-conditional label swaps
    rng = np.random.default_rng(11)
    n = 40000
    y = rng.random(n) < 0.3
    s = rng.normal(size=n) + 0.8 * y
    A = P.auc_pt(y, ~y, s)
    e_n, e_p = 0.15, 0.05
    neg_to_pos = (~y) & (rng.random(n) < e_p * y.sum() / (~y).sum() / (1 - e_p))
    pos_to_neg = y & (rng.random(n) < e_n * (~y).sum() / y.sum() / (1 - e_n))
    yo = (y & ~pos_to_neg) | neg_to_pos
    en = (y & ~yo).sum() / (~yo).sum()
    ep = (~y & yo).sum() / yo.sum()
    obs = P.auc_pt(yo, ~yo, s)
    assert abs((obs - 0.5) - (A - 0.5) * (1 - en - ep)) < 0.01
