"""The one-pass sweep must reproduce standalone runs at every grid threshold, with fewer real LM calls."""
import re

from fakes import FakeLM, FakeRetriever, toks
from src.baselines import dragin, dragin_sweep, flare, flare_sweep

ITEM = {"id": "q1", "question": "What is the capital of France?", "lang": "en", "answers": ["Paris"]}


def _ctx(p):
    return re.match(r"Q:(.*)\|P:(.*)\|A:(.*)", p, re.S).group(2)


def flare_script(p):
    if _ctx(p):
        return toks(" The capital is Paris.")
    return toks(" The capital is Lyon. It is big.", overrides={"Lyon.": (0.3, 2.0), "big.": (0.6, 1.0)})


def dragin_script(p):
    if _ctx(p):
        return toks(" The capital is Paris.")
    return toks(" The capital is Lyon. It is big.", ent=0.1, overrides={"Lyon.": (0.5, 3.0), "big.": (0.5, 1.5)})


def _check(mod, sweep_mod, param, script):
    ref = {}
    for t in sweep_mod.run.__defaults__[1]:  # grid
        out = mod.run(ITEM, None, None, FakeRetriever(), lm=FakeLM(script), **{param: t})
        ref[t] = out
    lm = FakeLM(script)
    row = sweep_mod.run(ITEM, None, None, FakeRetriever(), lm=lm)
    assert [r["threshold"] for r in row["sweep"]] == list(ref)
    for r in row["sweep"]:
        o = ref[r["threshold"]]
        for k in ("answer", "n_retrieval_calls", "n_lm_calls", "triggers", "retrieval_queries"):
            assert r[k] == o[k], (r["threshold"], k)
        assert r["latency_s"] >= 0
    assert row["n_real_generate"] == len(lm.prompts) < sum(r["n_lm_calls"] for r in row["sweep"])
    d = mod.DEFAULTS[param]
    assert row["answer"] == ref[d]["answer"] and row["default_threshold"] == d
    return row, ref


def test_flare_sweep_matches_standalone_runs():
    row, ref = _check(flare, flare_sweep, "theta", flare_script)
    assert abs(row["step1_score"] - 0.3) < 1e-9  # first sentence "The capital is Lyon." min p
    for t, o in ref.items():  # step 1 fires iff min p <= theta
        assert o["triggers"][0] == (row["step1_score"] <= t)
    assert ref[0.0]["n_retrieval_calls"] == 0 and ref[1.0]["n_retrieval_calls"] >= 1


def test_dragin_sweep_matches_standalone_runs():
    row, ref = _check(dragin, dragin_sweep, "threshold", dragin_script)
    s = row["step1_score"]
    assert s is not None and s > 1.0
    for t, o in ref.items():
        assert o["triggers"][0] == (s > t)
    assert ref[1e9]["n_retrieval_calls"] == 0
