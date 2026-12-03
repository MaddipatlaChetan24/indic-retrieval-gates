"""Tests for analysis/review2.py (review round 2 additions)."""
import numpy as np
import pandas as pd
import pytest

from analysis import experiments as X
from analysis import review2 as R
from analysis import rq1_confound as RC
from analysis import synthetic
from analysis.load import build_frame
from analysis.scoring import score_all
from src.conformal import crc_threshold


@pytest.fixture(scope="module")
def scored(tmp_path_factory):
    root = tmp_path_factory.mktemp("syn_r2")
    synthetic.make(root, n=300)
    df, hidden = build_frame(root / "results", root / "processed", "qwen2.5-7b")
    df, info = score_all(df, hidden, ablations=False)
    return df, info


def test_boot_auc_matches_fast_auc():
    rng = np.random.default_rng(0)
    y, s = rng.random(80) < 0.3, np.round(rng.normal(size=80), 1)  # ties included
    idx = rng.integers(0, 80, (25, 80))
    v = R.boot_auc(y, s, idx, chunk=7)
    assert np.allclose(v, [RC.fast_auc(y[i], s[i]) for i in idx], equal_nan=True)


def test_rq1_diff_all_reproduces_rq1_diff(scored):
    df, _ = scored
    a, b = R.rq1_diff_all(df, 60), RC.diff_table(df, 60)
    m = a.merge(b, on=["subset", "signal", "target", "lang"])
    assert len(m) == len(a) == len(b) > 0
    for c in ("diff", "lo", "hi", "p_boot"):
        assert np.allclose(m[f"{c}_x"], m[f"{c}_y"], equal_nan=True), c
    s = R.rq1_diff_summary(a.assign(model="qwen2.5-7b"))
    top = s[(s.signal == "all")]
    assert (top.n_sig_drop + top.n_sig_rise <= top.n_cells).all()
    assert set(top.target) == {"helps", "cb_wrong"}


def test_guarantee_shift_cell_by_hand(scored):
    df, _ = scored
    t = R.guarantee_shift(df, (0.2,))
    assert set(t.direction) == {"native->parallel", "parallel->native"}
    assert set(t.rows) == set(R.ROWSETS)
    d = X.labelled(df)
    cal = d[(d.subset == "native") & (d.split == "cal") & (d.lang == "hi")]
    te = d[(d.subset == "parallel") & (d.split == "test") & (d.lang == "hi")]
    tau = crc_threshold(cal.score__gate_lang, cal.helps, 0.2, "fnr")
    r = te.score__gate_lang.to_numpy() > tau
    h = te.helps.to_numpy(bool)
    row = t[(t.rows == "cal->test") & (t.direction == "native->parallel") & (t.lang == "hi") & (t.setting == "full_lang")]
    assert len(row) == 1
    assert np.isclose(row.miss.iloc[0], (~r[h]).mean()) and np.isclose(row.budget.iloc[0], r.mean())
    assert row.n_test_pos.iloc[0] == h.sum()
    c = R.shift_counts(t.assign(model="qwen2.5-7b"))
    assert (c.within_alpha <= c.n_cells_with_test_pos).all()


def test_dup_drop_ids_only_non_train():
    df = pd.DataFrame(dict(id=["te-nat-0045", "te-nat-0078", "te-nat-0162", "te-nat-0486"],
                           split=["train", "cal", "test", "train"]))
    assert R.dup_drop_ids([("te-nat-0045", "te-nat-0078"), ("te-nat-0162", "te-nat-0486")], df) == \
        {"te-nat-0078", "te-nat-0162"}


def test_adaptive_rag_tests(scored):
    df, info = scored
    df = df.assign(score__base_adaptive_rag=df.score__max_entropy + np.random.default_rng(1).normal(0, .5, len(df)))
    _, dec = X.settings_table(df, info, (0.2,))
    t = R.adaptive_rag_tests(df, dec, info, 0.2, n_boot=50)
    assert {"always_rag", "max_entropy@matched_budget"} <= set(t.comparator)
    assert any(c.startswith("LAG full_lang") for c in t.comparator)
    m = t[t.comparator == "max_entropy@matched_budget"]
    assert np.allclose(m.baseline_retr_rate, m.comparator_retr_rate)
    p = R.pvalues_10k(df, dec, {}, info, n_boot=60)
    assert {"p_1k", "p_10k"} <= set(p) and p.p_10k.between(0, 1).all()


def test_accuracy_by_subset_has_en_parallel(scored):
    df, _ = scored
    t = R.accuracy_by_subset(df, n_boot=20)
    g = t[(t.lang == "en") & (t.subset == "parallel") & (t["pass"] == "cb") & (t.split == "all")]
    assert len(g) == 1
    assert np.isclose(g.in_acc.iloc[0], df[(df.lang == "en") & (df.subset == "parallel")].cb_in_acc.mean())
