"""Tests for analysis/guarantee_proxy.py (observable-proxy Mondrian groups) and referee.canonical_p_all."""
import numpy as np
import pandas as pd
import pytest

from analysis import guarantee_proxy as P
from analysis import referee as R
from analysis import synthetic
from analysis.load import build_frame
from analysis.scoring import score_all

COLS = ["miss", "budget", "acc_in", "hurts_retrieved"]


@pytest.fixture(scope="module")
def scored(tmp_path_factory):
    root = tmp_path_factory.mktemp("syn_proxy")
    synthetic.make(root, n=300)
    df, hidden = build_frame(root / "results", root / "processed", "qwen2.5-7b")
    df, _ = score_all(df, hidden, ablations=False)
    rng = np.random.default_rng(0)
    return df.assign(bm25_top1=rng.gamma(4, 3, len(df)), entity_coverage=rng.uniform(0, 1, len(df)))


def test_bins_fit_on_train_only(scored):
    d = scored[scored.label.notna()].copy()
    b0 = P.proxy_bins(d, "bm25_top1")
    nontrain = (d.split != "train").to_numpy()
    d2 = d.copy()
    d2.loc[nontrain, "bm25_top1"] = d2.loc[nontrain, "bm25_top1"] * 100  # moves non-train rows, not the edges
    b1 = P.proxy_bins(d2, "bm25_top1")
    assert (b0[~nontrain] == b1[~nontrain]).all()
    assert set(b0.unique()) <= {0, 1, 2}
    d3 = d.copy()
    d3.loc[d3.index[:5], "bm25_top1"] = np.nan
    assert (P.proxy_bins(d3, "bm25_top1").iloc[:5] == -1).all()


def test_language_only_and_source_rows_reproduce_referee(scored):
    a = (0.2,)
    t = P.resplit_proxy(scored, a, reps=5)
    m = R.mondrian_source(scored, a, reps=5)
    j = m.merge(t, on=["rows", "lang", "score", "alpha", "test_source", "calibration"])
    assert len(j) == len(m) and all(np.allclose(j[c + "_x"], j[c + "_y"], equal_nan=True) for c in COLS)
    s = P.shift_proxy(scored, a)
    sm = R.shift_matched(scored, a)
    sm = sm[sm.rule == "own CRC threshold"]
    j = sm.merge(s[s.calibration == "lang"], on=["rows", "direction", "lang", "alpha", "setting"])
    assert len(j) == len(sm) and all(np.allclose(j[c + "_x"], j[c + "_y"], equal_nan=True) for c in COLS)


def test_proxy_equal_to_source_reproduces_lang_x_source(scored, monkeypatch):
    monkeypatch.setattr(P, "proxy_bins", lambda d, col, k=3: pd.Series((d.subset == "parallel").astype(int).to_numpy(),
                                                                       index=d.index))
    t = P.resplit_proxy(scored, (0.2,), reps=5, proxies=("bm25_top1",))
    a = t[t.calibration == "lang_x_source"].reset_index(drop=True)
    b = t[t.calibration == "lang_x_proxy:bm25_top1"].reset_index(drop=True)
    assert len(a) and all(np.allclose(a[c], b[c], equal_nan=True) for c in COLS)


def test_matched_budget_rows_and_summary(scored):
    s = P.shift_proxy(scored, (0.2,))
    k = ["rows", "direction", "lang", "alpha", "setting"]
    own = s[s.calibration == "lang_x_proxy:bm25_top1"]
    mat = s[s.calibration == "lang@budget_of:lang_x_proxy:bm25_top1"]
    j = own.merge(mat, on=k)
    assert len(j) == len(own) and np.allclose(j.budget_x, j.budget_y)
    t = P.compute("qwen2.5-7b", scored, (0.2,), reps=3)
    sm = P.summary(t)
    assert {"shift", "resplit"} <= set(sm.test) and (sm.cells_within_alpha <= sm.n_cells).all()


def test_canonical_p_all(tmp_path):
    k = dict(model=["m"] * 3, subset=["all"] * 3, signal=["max_entropy"] * 3, lang=["en", "hi", "te"])
    pd.DataFrame(dict(k, p_all=[np.nan, .001, .2], p_all_holm=[np.nan, .018, .4])).to_csv(
        tmp_path / "rq1_decomposition.csv", index=False)
    pd.DataFrame(dict(model=["m"] * 4, subset=["all"] * 4, signal=["max_entropy"] * 4, lang=["hi", "te", "hi", "te"],
                      target=["helps", "helps", "cb_wrong", "cb_wrong"], p_boot=[.002, .3, .9, .9],
                      p_boot_holm=[.027, .6, 1, 1])).to_csv(tmp_path / "rq1_diff_all.csv", index=False)
    d = R.canonical_p_all(tmp_path)
    assert np.isnan(d.p_all[0]) and list(d.p_all[1:]) == [.002, .3] and list(d.p_all_holm[1:]) == [.027, .6]
    assert list(d.p_all_decomp_draws[1:]) == [.001, .2]
    d2 = R.canonical_p_all(tmp_path)  # idempotent: the original draws are not overwritten on a second call
    assert list(d2.p_all_decomp_draws[1:]) == [.001, .2]
