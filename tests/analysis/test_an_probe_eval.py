import numpy as np

from analysis.stats import auc, cohen_kappa, mcnemar, paired_bootstrap
from src.evaluate import exact_match, gain_label, in_accuracy, token_f1
from src.probe import probe_scores, train_probe


def _data(seed=0, n=200, d=16):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=d)
    langs = np.repeat(["en", "hi", "te"], n)
    splits = np.tile(np.where(np.arange(n) < 0.6 * n, "train", "test"), 3)
    y = rng.integers(0, 2, 3 * n)
    H = rng.normal(size=(3 * n, d)) + np.outer(2 * y - 1, w) * 0.5
    return H, y, langs, splits


def test_probe_trained_on_english_rows_only():
    H, y, langs, splits = _data()
    p = train_probe(H, y, langs, splits)
    assert p.trained_langs == {"en"}
    assert p.n_train == int(((langs == "en") & (splits == "train")).sum())
    # changing every non-English row (features and labels) must not change the probe
    H2, y2 = H.copy(), y.copy()
    other = langs != "en"
    H2[other] = np.random.default_rng(9).normal(size=H2[other].shape) * 50
    y2[other] = 1 - y2[other]
    # also corrupt English non-train rows
    en_test = (langs == "en") & (splits != "train")
    y2[en_test] = 1 - y2[en_test]
    p2 = train_probe(H2, y2, langs, splits)
    np.testing.assert_allclose(p.predict(H), p2.predict(H))


def test_probe_scores_zero_shot_and_oof():
    H, y, langs, splits = _data(1)
    s = probe_scores(H, y, langs, splits)
    assert not np.isnan(s).any()
    for l in ("en", "hi", "te"):
        assert auc(y[langs == l], s[langs == l]) > 0.7


def test_probe_untrainable_returns_nan():
    H, y, langs, splits = _data(2)
    s = probe_scores(H, y, np.full(len(y), "hi"), splits)  # no English rows
    assert np.isnan(s).all()


def test_metrics_and_labels():
    assert in_accuracy("It was Mahatma Gandhi.", ["mahatma gandhi"]) == 1
    assert in_accuracy("Gandhiji", ["gandhi"]) == 0
    assert exact_match("The Ganges", ["ganges"]) == 1
    assert abs(token_f1("new delhi india", ["New Delhi"]) - 0.8) < 1e-9
    assert in_accuracy("हिंदी उत्तर", ["हिंदी"]) == 1
    assert [gain_label(0, 1), gain_label(1, 0), gain_label(1, 1), gain_label(0, 0)] == ["helps", "hurts", "wasted", "useless"]


def test_stats():
    a, b = np.array([1, 1, 1, 0, 1, 1]), np.array([0, 0, 1, 0, 1, 0])
    m = mcnemar(a, b)
    assert (m["a_only"], m["b_only"]) == (3, 0)
    assert paired_bootstrap(a, b)["diff"] == 0.5
    assert cohen_kappa(a, a) == 1.0
    assert np.isnan(auc([1, 1], [0.1, 0.2]))
