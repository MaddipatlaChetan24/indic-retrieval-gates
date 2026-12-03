"""Tests for analysis/referee3.py (referee round 3: accuracy-tuned gates, refit-aware LAG - max entropy)."""
import numpy as np
import pytest

from analysis import panel as P
from analysis import referee3 as R3
from analysis import synthetic
from analysis.load import build_frame
from analysis.scoring import score_all


@pytest.fixture(scope="module")
def scored(tmp_path_factory):
    root = tmp_path_factory.mktemp("syn_r3")
    synthetic.make(root, n=200)
    df, hidden = build_frame(root / "results", root / "processed", "qwen2.5-7b")
    df, _ = score_all(df, hidden, ablations=False)
    return df, hidden


def test_tune_tau_rule():
    cb = np.array([1, 0, 0, 1], float)
    rag = np.array([1, 1, 0, 0], float)
    s = np.array([.1, .9, .5, .2])
    # retrieving rows with s > .2 (ids 1, 2) gives 3/4, as does s > .5 (id 1 only): tie -> lower retrieval rate
    tau, acc, rate = R3.tune_tau(s, cb, rag)
    assert (tau, acc, rate) == (.5, .75, .25)
    # always retrieving wins when RAG is never worse
    tau, acc, rate = R3.tune_tau(s, np.zeros(4), np.ones(4))
    assert np.isneginf(tau) and acc == 1 and rate == 1


def test_crossfit_rows_match_panel_and_lean(scored):
    df, hidden = scored
    cf = P.crossfit(df, hidden, (0.2,))
    R = R3.crossfit_rows(df, hidden)
    T = R[R.split == "test"].set_index(["lang", "id"]).sort_index()
    H = cf["held"].set_index(["lang", "id"]).sort_index()
    assert len(T) == len(H)
    for m in ("gate_lang", "max_entropy", "twopart_lang"):
        np.testing.assert_allclose(T[f"score__{m}"], H[f"score__{m}"])
    L = R3.crossfit_rows(df, hidden, lean=True)
    np.testing.assert_allclose(L.score__gate_lang, R.score__gate_lang, atol=1e-12)
    b = P.crossfit_budget_auc(df, cf, 20)
    ref = b[b.method == "gate_lang - max_entropy"].set_index("lang").auc
    for l, v in R3.area_diff(R).items():
        assert np.isclose(v, ref[l])


def test_boot_sample_keeps_parallel_keys_together(scored):
    df, hidden = scored
    df = df.copy()  # synthetic ids are language-specific; give parallel rows real-style shared keys (xx-par-NNNN)
    par = df.subset.eq("parallel")
    df.loc[par, "id"] = df[par].lang + "-par-" + df[par].groupby("lang").cumcount().map("{:04d}".format)
    db, hb, g = R3.boot_sample(df, hidden, np.random.default_rng(0))
    for l in hb:
        assert len(hb[l]) == (db.lang == l).sum()
    par = db.subset.eq("parallel")
    cnt = db[par].groupby(["lang"]).apply(lambda x: P.qkey(x).value_counts().sort_index().tolist())
    assert all(c == cnt.iloc[0] for c in cnt)  # same multiplicity of each parallel key in every language
    folds = P.assign_folds(db)
    assert (folds.groupby(g).nunique() == 1).all()  # copies of a question share a fold
