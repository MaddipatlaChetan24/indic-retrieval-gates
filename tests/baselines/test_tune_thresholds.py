"""Offline tuned-threshold evaluation on synthetic sweep rows."""
import numpy as np
import pandas as pd

from src.baselines.tune_thresholds import select_threshold, table

GRID = [0.0, 0.5, 0.8, 1.0]


def _sweep_row(i, lang, opt_t):
    """Answer correct iff threshold == opt_t (language-specific optimum); retrieval iff threshold >= 0.5."""
    return {"id": i, "lang": lang, "answers": ["x"], "default_threshold": 0.8, "answer": "x" if opt_t == 0.8 else "y",
            "sweep": [{"threshold": t, "answer": "x" if t == opt_t else "y", "n_retrieval_calls": int(t >= .5),
                       "n_lm_calls": 1 + int(t >= .5), "latency_s": 0.1} for t in GRID]}


def _data():
    opt = {"en": 0.5, "hi": 1.0}
    sweeps, frame = {}, []
    for lang in opt:
        rows = []
        for k in range(40):
            i, sp = f"{lang}-{k}", "cal" if k < 20 else "test"
            rows.append(_sweep_row(i, lang, opt[lang]))
            frame.append(dict(id=i, lang=lang, split=sp, label="helps", cb_in_acc=0.0, rag_in_acc=float(k % 2)))
        sweeps[(lang, "flare")] = rows
    return pd.DataFrame(frame), sweeps


def scorer(r):
    ok = float(r["answer"] in r["answers"])
    return {"in_acc": ok, "f1": ok}


def test_select_threshold_ties_prefer_lower_budget_then_default():
    per = {0.5: {"a": (1, 1, True, 1, 2, 0)}, 0.8: {"a": (1, 1, True, 1, 2, 0)}, 0.0: {"a": (1, 1, False, 0, 1, 0)}}
    assert select_threshold(per, ["a"], 0.8) == (0.0, 1.0)
    per.pop(0.0)
    assert select_threshold(per, ["a"], 0.8)[0] == 0.8


def test_table_en_vs_lang_tuned():
    df, sweeps = _data()
    lag = {(0.2, "hi", "full_lang"): (np.array([f"hi-{k}" for k in range(20, 40)]), np.ones(20), np.ones(20, bool))}
    t = table(df, sweeps, lag, scorer=scorer, n_boot=200).set_index(["lang", "tuning"])
    assert t.loc[("hi", "en_tuned"), "threshold"] == 0.5 and t.loc[("hi", "en_tuned"), "acc_in"] == 0.0
    assert t.loc[("hi", "lang_tuned"), "threshold"] == 1.0 and t.loc[("hi", "lang_tuned"), "acc_in"] == 1.0
    assert t.loc[("en", "en_tuned"), "threshold"] == t.loc[("en", "lang_tuned"), "threshold"] == 0.5
    assert t.loc[("hi", "default"), "threshold"] == 0.8 and t.loc[("hi", "default"), "retr_rate"] == 1.0
    r = t.loc[("hi", "lang_tuned")]
    assert r["vs_default_mcnemar_baseline_only"] == 20 and r["vs_default_mcnemar_p"] < 1e-4
    assert r["vs_always_rag_mcnemar_baseline_only"] == 10 and r["vs_lag_full_lang_acc"] == 1.0
    assert "vs_lag_full_lang_acc" not in t.columns or np.isnan(t.loc[("en", "default"), "vs_lag_full_lang_acc"])
    assert (t["n"] == 20).all() and (t.loc[("hi", "en_tuned"), "n_cal_tune"] == 20)


def test_table_restricts_to_given_test_ids():
    df, sweeps = _data()
    t = table(df, sweeps, test_ids={"hi": {"hi-20", "hi-21"}}, scorer=scorer, n_boot=50)
    assert set(t[t.lang == "hi"].n) == {2} and set(t[t.lang == "en"].n) == {20}
