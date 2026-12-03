import numpy as np
import pytest

from src.conformal import apply_thresholds, crc_threshold, mondrian_thresholds, realized_risk


def _lang_data(rng, n, shift, sep=1.5, helps_rate=0.3):
    """Planted effect: helps rows score higher by `sep`; whole language shifted by `shift` (overconfidence)."""
    helps = rng.random(n) < helps_rate
    s = rng.normal(0, 1, n) + sep * helps + shift
    return s, helps


@pytest.mark.parametrize("alpha", [0.1, 0.2, 0.3])
def test_crc_controls_fnr_on_average(alpha):
    rng = np.random.default_rng(0)
    risks = []
    for _ in range(400):
        s, h = _lang_data(rng, 400, 0.0)
        cal, test = slice(0, 200), slice(200, 400)
        tau = crc_threshold(s[cal], h[cal], alpha)
        risks.append(realized_risk(s[test] > tau, h[test]))
    assert np.mean(risks) <= alpha + 0.01
    assert np.mean(risks) >= alpha - 0.08  # not vacuous (not always-retrieve)


@pytest.mark.parametrize("alpha", [0.1, 0.2, 0.3])
def test_mondrian_per_language_vs_english_threshold(alpha):
    """English threshold under-retrieves in an overconfident language; Mondrian restores error <= alpha per language."""
    rng = np.random.default_rng(1)
    shifts = {"en": 0.0, "hi": -1.0, "te": -1.5}
    per_lang, en_thr = {l: [] for l in shifts}, {l: [] for l in shifts}
    for _ in range(300):
        cs, ch, cg, ts, th, tg = [], [], [], [], [], []
        for l, sh in shifts.items():
            s, h = _lang_data(rng, 300, sh)
            cs.append(s[:150]); ch.append(h[:150]); cg += [l] * 150
            ts.append(s[150:]); th.append(h[150:]); tg += [l] * 150
        cs, ch, ts, th = map(np.concatenate, (cs, ch, ts, th))
        cg, tg = np.array(cg), np.array(tg)
        taus = mondrian_thresholds(cs, ch, cg, alpha)
        ret = apply_thresholds(ts, tg, taus)
        ret_en = apply_thresholds(ts, tg, taus["en"])
        for l in shifts:
            m = tg == l
            per_lang[l].append(realized_risk(ret[m], th[m]))
            en_thr[l].append(realized_risk(ret_en[m], th[m]))
    for l in shifts:
        assert np.mean(per_lang[l]) <= alpha + 0.015, (l, np.mean(per_lang[l]))
    # planted effect: English threshold violates alpha in shifted languages
    assert np.mean(en_thr["te"]) > alpha + 0.1


def test_crc_small_n_falls_back_to_always_retrieve():
    assert crc_threshold([0.1, 0.9], [1, 1], 0.1) == -np.inf  # 1/(n+1) > alpha
    assert crc_threshold([0.1, 0.9], [0, 0], 0.1) == -np.inf  # no helps rows


def test_miss_risk_variant():
    rng = np.random.default_rng(2)
    risks = []
    for _ in range(300):
        s, h = _lang_data(rng, 400, 0.0)
        tau = crc_threshold(s[:200], h[:200], 0.1, risk="miss")
        risks.append(realized_risk(s[200:] > tau, h[200:], "miss"))
    assert np.mean(risks) <= 0.1 + 0.01
