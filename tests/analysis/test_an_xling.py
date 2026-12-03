import numpy as np
import pandas as pd

from analysis import make_all
from analysis.experiments import translated_pass_table
from src import signals
from src.signals import robust_match, xling_disagreement


def test_robust_match_and_string_disagreement():
    assert robust_match("जवाहरलाल नेहरू", "Jawaharlal Nehru")
    assert robust_match("Nehru", "Jawaharlal Nehru")
    assert not robust_match("", "Nehru") and not robust_match("Agra", "Delhi")
    assert xling_disagreement("आगरा", "Agra") == 0.0 and xling_disagreement("आगरा", "Delhi") == 1.0
    assert np.isnan(xling_disagreement("आगरा", None))


class FakeEncoder:
    """cosine 0.9 for listed paraphrase pairs, else 0.2."""
    SAME = {frozenset({"New Delhi", "दिल्ली शहर"})}

    def __init__(self, *a, **k):
        pass

    def sim(self, a, b):
        return np.array([0.9 if frozenset({x, y}) in self.SAME else 0.2 for x, y in zip(a, b)])


def test_xling_sim_continuous(monkeypatch):
    monkeypatch.setattr(signals, "TextEncoder", FakeEncoder)
    df = pd.DataFrame({"lang": ["en", "hi", "hi", "hi"], "cb_answer": ["Delhi", "दिल्ली शहर", "आगरा", "चेन्नई"],
                       "tr_answer": [None, "New Delhi", "Agra", "Mumbai"]})
    out, info = make_all._xling(df.copy(), "fake", None)
    hi = out[out.lang == "hi"]
    # robust string match -> 1; otherwise cosine; no learned threshold
    np.testing.assert_allclose(hi.xling_sim, [0.9, 1.0, 0.2])
    np.testing.assert_allclose(hi.xling_disagree, [0.1, 0.0, 0.8])
    assert np.isnan(out.loc[0, "xling_sim"])  # English: undefined (#3)
    assert info["xling_agree_rate_at_0.8_by_lang"]["hi"] == 2 / 3  # a-priori binary cutoff 0.8
    # without an encoder: string match only
    out2, _ = make_all._xling(df.copy(), None, None)
    np.testing.assert_allclose(out2[out2.lang == "hi"].xling_sim, [0.0, 1.0, 0.0])


def test_translated_pass_table_flags_mt():
    df = pd.DataFrame({"lang": ["hi"] * 4, "subset": ["parallel", "parallel", "native", "native"],
                       "tr_in_acc": [1, 0, 1, 1], "tr_in_acc_no_mt": [1, 0, 0, 1], "tr_in_acc_strict": [1, 0, 0, 0],
                       "tr_has_mt_gold": [False, False, True, True], "tr_correct_via_mt_only": [False, False, True, False]})
    t = translated_pass_table(df).iloc[0]
    assert t.acc_parallel_clean == 0.5 and t.n_rows_with_mt_gold == 2 and t.n_correct_only_via_mt == 1
    assert t.acc_all == 0.75 and t.acc_all_no_mt == 0.5


def test_entity_coverage_reuses_llm_independent():
    from src.baselines.llm_independent import coverage_features
    from src.signals import entity_coverage_features, question_features
    hits = [{"title": "Agra", "text": "Agra is a city on the Yamuna", "score": 12.0},
            {"title": "Taj Mahal", "text": "mausoleum in Agra", "score": 7.5}]
    q = "Which river flows through Agra?"
    f = entity_coverage_features(q, "en", hits)
    ref = coverage_features(q, "en", hits)
    assert (f["entity_coverage"], f["entity_coverage_title"], f["bm25_top1"], f["bm25_gap"]) == \
        (ref["cov_text"], ref["cov_title"], ref["bm25_top1"], ref["bm25_gap"])
    assert np.isnan(question_features(q, q, "en", None)["entity_coverage"])


def test_baseline_comparison_uses_common_ids():
    from analysis.experiments import common_ids, online_baselines
    df = pd.DataFrame({"id": [f"q{i}" for i in range(6)], "lang": "hi", "split": "test", "label": "helps",
                       "answers_en": [[]] * 6})
    brows = {("hi", "flare"): [{"id": f"q{i}", "answer": "x", "answers": ["x"], "n_retrieval_calls": 1} for i in (0, 1, 2, 3)],
             ("hi", "dragin"): [{"id": f"q{i}", "answer": "y", "answers": ["x"], "n_retrieval_calls": 0} for i in (1, 2, 3, 4)]}
    assert common_ids(df, brows) == {"hi": {"q1", "q2", "q3"}}
    ids = np.array([f"q{i}" for i in range(6)])
    dec = {(0.2, "hi", "full_lang"): (ids, np.ones(6), np.zeros(6, bool)),
           (0.1, "hi", "never"): (ids, np.zeros(6), np.zeros(6, bool))}
    t = online_baselines(df, brows, dec, alphas=(0.1, 0.2))
    assert (t.n == 3).all() and set(t.method) == {"baseline:flare", "baseline:dragin", "full_lang", "never"}
    assert t.set_index("method").loc["baseline:flare", "acc_in"] == 1.0
