import pandas as pd
import pytest

from analysis.experiments import script_diagnostic
from src import evaluate as E

POSITIVE = [
    ("Agra", "आगरा"), ("Jawaharlal Nehru", "जवाहरलाल नेहरू"), ("It was Jawaharlal Nehru.", "जवाहरलाल नेहरू"),
    ("Mumbai", "मुंबई"), ("Delhi", "दिल्ली"), ("Lucknow", "लखनऊ"), ("Varanasi", "वाराणसी"),
    ("Radha Krishna Jagarlamudi", "రాధా కృష్ణ జాగర్లమూడి"), ("Hyderabad", "హైదరాబాద్"),
    ("Radha Krishna Jagarlamudi", "ராதா கிருஷ்ணன ஜகர்லமுடி"), ("Chennai", "சென்னை"),
    ("Rabindranath Tagore", "রবীন্দ্রনাথ ঠাকুর"), ("Bengaluru", "বেঙ্গালুরু"), ("Kolkata", "কলকাতা"),
    ("1947", "१९४७"),
]
NEGATIVE = [("Nehru", "गांधी"), ("Delhi", "आगरा"), ("Patna", "पुणे"), ("Agra", "अगरतला"), ("Delhi", "Dhaka")]


@pytest.mark.parametrize("pred,gold", POSITIVE)
def test_latin_answer_matches_native_gold(pred, gold):
    assert E.in_accuracy(pred, [gold]) == 1
    if not pred.startswith("It was"):
        assert E.exact_match(gold, [pred]) == 1  # symmetric: native answer vs Latin gold
    assert E.token_f1(pred, [gold]) > 0


@pytest.mark.parametrize("pred,gold", POSITIVE[:-1])
def test_strict_mode_does_not_match_across_scripts(pred, gold):
    assert E.in_accuracy(pred, [gold], robust=False) == 0


@pytest.mark.parametrize("pred,gold", NEGATIVE)
def test_no_false_match(pred, gold):
    assert E.in_accuracy(pred, [gold]) == 0


def test_robust_only_adds_matches():
    assert E.in_accuracy("आगरा", ["आगरा"]) == E.in_accuracy("आगरा", ["आगरा"], robust=False) == 1


def test_options_and_en_aliases():
    row = {"answer": "Radha Krishna Jagarlamudi", "answers": ["राधा कृष्णा जागरलामुडी"]}
    assert E.score_row(row)["in_acc"] == 1
    try:
        E.configure(script_robust=False)
        assert E.score_row(row)["in_acc"] == 0
        assert E.score_row(row, answers_en=["Radha Krishna Jagarlamudi"])["in_acc"] == 1  # English alias
        E.configure(accept_en_aliases=False)
        assert E.score_row(row, answers_en=["Radha Krishna Jagarlamudi"])["in_acc"] == 0
    finally:
        E.configure(script_robust=True, accept_en_aliases=True)
    assert E.score_row_strict(row)["in_acc"] == 0


def test_script_of_and_xling_agreement():
    assert [E.script_of(x) for x in ("Agra", "आगरा", "Agra आगरा", "1947", "16世紀", "")] == \
        ["latin", "native", "mixed", "none", "other", "none"]
    assert E.string_agreement("जवाहरलाल नेहरू", "Jawaharlal Nehru") == 1.0


def test_script_diagnostic_table():
    df = pd.DataFrame({"lang": ["hi"] * 3, "answers": [["आगरा"], ["मुंबई"], ["दिल्ली"]], "answers_en": [["Agra"], [], []],
                       "cb_answer": ["Agra", "मुंबई", "Chennai"]})
    df["cb_script"] = df.cb_answer.map(E.script_of)
    t = script_diagnostic(df).iloc[0]
    assert t["pass"] == "closed_book" and t.n == 3
    assert abs(t.share_latin - 2 / 3) < 1e-9
    assert abs(t.in_acc_strict - 1 / 3) < 1e-9 and abs(t.in_acc_translit - 2 / 3) < 1e-9


def test_judge_robust_only_stratum(tmp_path):
    import numpy as np
    from analysis import judge
    n = 200
    rng = np.random.default_rng(0)
    robust = rng.random(n) < 0.2
    df = pd.DataFrame({"model": "m", "lang": "hi", "id": [f"q{i}" for i in range(n)], "split": "test",
                       "question": "q", "answers": [["आगरा"]] * n, "answers_en": [["Agra"]] * n,
                       "cb_answer": "Agra", "cb_in_acc": 1, "cb_in_acc_strict": np.where(robust, 0, 1), "cb_f1": 1.0,
                       "rag_answer": "आगरा", "rag_in_acc": 1, "rag_in_acc_strict": 1, "rag_f1": 1.0})
    judge.export(df, tmp_path / "j.csv")
    j = pd.read_csv(tmp_path / "j.csv")
    assert len(j) == 100
    r = j[j.stratum == "robust_only"]
    assert len(r) == min(30, robust.sum()) and (r.auto_in_acc_strict == 0).all()
    # weights reproduce the population size of (question, pass) units
    assert abs(j.weight.sum() - 2 * n) < 1e-6
    j["human_correct"] = 1
    j.loc[r.index[:3], "human_correct"] = 0
    j.to_csv(tmp_path / "j.csv", index=False)
    a = judge.agreement(tmp_path / "j.csv")
    row = a[(a.lang == "hi") & (a.vs == "auto_in_acc")].iloc[0]
    assert abs(row.robust_only_false_pos_rate - 3 / len(r)) < 1e-9


NUMERALS = [  # (pred, gold) per language, both directions checked
    ("4", "four"), ("4", "चार"), ("4", "నాలుగు"), ("4", "চার"), ("four", "चार"), ("four", "నాలుగు"), ("four", "চার"),
    ("४", "4"), ("౪", "4"), ("৪", "4"), ("४", "चार"), ("౪", "నాలుగు"), ("৪", "চার"),
    ("15", "पंद्रह"), ("15", "పదిహేను"), ("15", "পনেরো"), ("fifteen", "15"),
    ("20", "बीस"), ("20", "ఇరవై"), ("20", "বিশ"), ("50", "पचास"), ("50", "యాభై"), ("50", "পঞ্চাশ"), ("fifty", "50"),
    ("100", "सौ"), ("100", "వంద"), ("100", "একশো"), ("hundred", "100"), ("5", "पाँच"),
    ("The four Vedas", "चार"), ("चारों वेद", "4"), ("চারটি", "four"), ("1947", "१९४७"),
]


@pytest.mark.parametrize("pred,gold", NUMERALS)
def test_numerals(pred, gold):
    assert E.in_accuracy(pred, [gold]) == 1


@pytest.mark.parametrize("pred,gold", [("3", "चार"), ("14", "चार"), ("40", "चार"), ("five", "నాలుగు"), ("1948", "१९४७")])
def test_numerals_negative(pred, gold):
    assert E.in_accuracy(pred, [gold]) == 0
