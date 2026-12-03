import numpy as np
import pytest

from src.baselines import adaptive_rag, global_conformal, llm_independent, single_estimator as se
from src.baselines._text import group_words, sentence_spans, token_spans

RNG = np.random.default_rng(13)


# ---------------- text helpers ----------------
def test_sentence_spans_danda_newline_and_min_len():
    assert len(sentence_spans("पहला वाक्य। दूसरा वाक्य।")) == 2
    assert len(sentence_spans("one\ntwo")) == 2
    assert sentence_spans("A. Bcdef. Ghijk.", min_len=5) == [(0, 9), (10, 16)]
    assert sentence_spans("pi is 3.14 ok.") == [(0, 14)]


def test_group_words():
    pieces = ["The", " cap", "ital", " is", " Paris", "."]
    vocab = {i: p for i, p in enumerate(pieces)}
    text, spans = token_spans(lambda ids: "".join(vocab[i] for i in ids), list(range(len(pieces))))
    assert group_words(text, spans) == [[0], [1, 2], [3], [4, 5]]


# ---------------- single estimators ----------------
def test_tune_threshold_picks_accuracy_max_and_prefers_fewer_retrievals():
    s = np.array([0.1, 0.2, 0.8, 0.9])
    cb = np.array([1, 1, 0, 0])
    rag = np.array([1, 1, 1, 1])
    tau = se.tune_threshold(s, cb, rag)
    assert tau == 0.2  # retrieve only the two high-uncertainty rows (ties -> fewer retrievals)
    assert se.policy_correct(se.decide(s, tau), cb, rag).mean() == 1.0


def test_english_tuned_threshold_uses_only_english():
    s = np.array([0.1, 0.9, 0.1, 0.9])
    cb = np.array([1, 0, 0, 0])
    rag = np.array([1, 1, 1, 1])
    langs = np.array(["en", "en", "hi", "hi"])
    assert se.english_tuned_threshold(s, cb, rag, langs) == 0.1
    with pytest.raises(ValueError):
        se.english_tuned_threshold(s, cb, rag, langs, ref_lang="te")


@pytest.mark.parametrize("budget", [0.0, 0.25, 0.5, 1.0])
def test_threshold_at_budget(budget):
    s = RNG.random(100)
    frac = se.decide(s, se.threshold_at_budget(s, budget)).mean()
    assert frac == pytest.approx(budget, abs=0.011)


# ---------------- global conformal ----------------
def _synthetic(n=4000):
    helps = RNG.random(n) < 0.3
    scores = RNG.normal(helps * 1.0, 1.0)
    langs = np.where(RNG.random(n) < 0.5, "en", "hi")
    return scores, helps, langs


def test_ltt_controls_risk_and_is_conservative_vs_crc():
    s, h, _ = _synthetic()
    s_te, h_te, _ = _synthetic()
    for alpha in (0.1, 0.2, 0.3):
        tau = global_conformal.ltt_threshold(s, h, alpha, delta=0.1)
        fnr = (~global_conformal.decide(s_te, tau)[h_te]).mean()
        assert fnr <= alpha + 0.03
        tau_crc = global_conformal.global_threshold(s, h, alpha, method="crc")
        assert tau <= tau_crc + 1e-12


def test_global_crc_matches_pooled_src_conformal():
    from src.conformal import crc_threshold

    s, h, _ = _synthetic(500)
    assert global_conformal.global_threshold(s, h, 0.2) == crc_threshold(s, h, 0.2)


def test_global_threshold_edge_cases_and_per_language_risk():
    assert global_conformal.ltt_threshold([0.1, 0.2], [0, 0], 0.1) == -np.inf  # no helps rows
    assert global_conformal.ltt_threshold([0.1, 0.2], [1, 1], 0.1) == -np.inf  # too few rows: always retrieve
    r = global_conformal.per_language_risk([1, 0, 0, 1], [1, 1, 1, 0], ["en", "en", "hi", "hi"])
    assert r == {"en": 0.5, "hi": 1.0}


# ---------------- LLM-independent features ----------------
def test_llm_independent_features_and_fit():
    hits = [{"docid": "1", "title": "Eiffel Tower", "text": "The Eiffel Tower is in Paris.", "score": 12.0},
            {"docid": "2", "title": "x", "text": "y", "score": 2.0}]
    item = {"lang": "en", "question": "Where is the Eiffel Tower?", "question_en": "Where is the Eiffel Tower?"}
    f = llm_independent.features(item, hits)
    assert f["lang=en"] == 1.0 and f["qtype=where"] == 1.0
    assert f["cov_text"] == 1.0 and f["cov_title"] == 1.0 and f["bm25_gap"] == 10.0
    assert np.isnan(llm_independent.features(item, None)["cov_text"])

    X, y = [], []
    for i in range(200):
        cov = RNG.random()
        X.append({"lang=hi" if i % 2 else "lang=en": 1.0, "cov_text": cov, "bm25_top1": 10 * cov,
                  "q_len": 8.0, "cov_title": np.nan if i % 7 == 0 else cov})
        y.append(int(cov < 0.4))
    m = llm_independent.fit(X[:150], y[:150])
    p = llm_independent.predict_proba(m, X[150:])
    acc = ((p > 0.5) == np.array(y[150:])).mean()
    assert p.shape == (50,) and acc > 0.85


# ---------------- Adaptive-RAG classifier ----------------
def test_adaptive_rag_labels_and_classifier(tmp_path):
    lab = adaptive_rag.silver_labels([1, 0, 0, 1], [1, 1, 0, 0])
    assert lab.tolist() == [0, 1, 1, 0]  # A if closed-book right, else B
    E = RNG.normal(size=(300, 16)).astype(np.float32)
    y = (E[:, 0] > 0).astype(int)
    clf = adaptive_rag.fit(E[:200], y[:200])
    p = adaptive_rag.predict_proba(clf, E[200:])
    assert ((p > 0.5) == y[200:]).mean() > 0.85
    assert adaptive_rag.predict_label(clf, E[200:]).dtype == bool
    with pytest.raises(ValueError):
        adaptive_rag.fit(E[:10], np.zeros(10))
    cache = tmp_path / "emb.npy"
    np.save(cache, E[:3])
    assert np.array_equal(adaptive_rag.embed(["a", "b", "c"], cache=str(cache)), E[:3])  # no encoder load
