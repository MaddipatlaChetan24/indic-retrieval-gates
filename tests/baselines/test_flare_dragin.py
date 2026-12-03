import re

import numpy as np

from fakes import FakeLM, FakeRetriever, toks
from src.baselines import dragin, flare
from src.baselines._text import token_spans

Q = "What is the capital of France?"
ITEM = {"id": "q1", "question": Q, "lang": "en", "answers": ["Paris"]}
REQUIRED = {"answer", "n_retrieval_calls", "n_lm_calls", "latency_s"}


def parse(prompt):
    m = re.match(r"Q:(.*)\|P:(.*)\|A:(.*)", prompt, re.S)
    return m.group(2), m.group(3)


# ---------------- FLARE ----------------
def test_flare_confident_no_retrieval():
    lm, ret = FakeLM(lambda p: toks(" Paris.")), FakeRetriever()
    out = flare.run(ITEM, None, None, ret, lm=lm)
    assert REQUIRED <= out.keys()
    assert out["answer"] == "Paris."
    assert (out["n_retrieval_calls"], out["n_lm_calls"]) == (0, 1)
    assert ret.queries == []


def test_flare_low_prob_triggers_masked_query_and_regeneration():
    def script(p):
        ctx, _ = parse(p)
        if ctx:
            return toks(" The capital is Paris.")
        return toks(" The capital is Lyon.", overrides={"Lyon.": (0.3, 2.0)})

    lm, ret = FakeLM(script), FakeRetriever()
    out = flare.run(ITEM, None, None, ret, lm=lm)
    assert out["answer"] == "The capital is Paris."
    assert (out["n_retrieval_calls"], out["n_lm_calls"]) == (1, 2)
    query, k = ret.queries[0]
    assert k == 5
    assert query == Q + " The capital is"  # question + masked look-ahead (p<=0.4 blanked)
    assert "Lyon" not in query
    assert out["triggers"] == [True]


def test_flare_theta_boundary_keeps_mid_prob_tokens_in_query():
    # p=0.6: triggers (<=0.8) but is kept in the query (>0.4)
    lm = FakeLM(lambda p: toks(" Paris.") if parse(p)[0] else toks(" Lyon.", overrides={"Lyon.": (0.6, 1.0)}))
    ret = FakeRetriever()
    out = flare.run(ITEM, None, None, ret, lm=lm)
    assert ret.queries[0][0] == Q + " Lyon."
    assert out["answer"] == "Paris."


def test_flare_sentence_by_sentence_with_prefix_and_persistent_ctx():
    def script(p):
        ctx, prefix = parse(p)
        if not prefix:
            return toks(" Paris is the capital. It has 2 million people.", overrides={"2": (0.2, 3.0)})
        if ctx:
            return toks(" It has 2.1 million people.")
        return toks(" It has 2 million people.", overrides={"2": (0.2, 3.0)})

    lm, ret = FakeLM(script), FakeRetriever()
    out = flare.run(ITEM, None, None, ret, lm=lm)
    assert out["answer"] == "Paris is the capital. It has 2.1 million people."
    assert (out["n_retrieval_calls"], out["n_lm_calls"]) == (1, 3)
    assert ret.queries[0][0] == Q + " It has million people."
    ctx, prefix = parse(lm.prompts[-1])
    assert ctx.startswith("d1") and prefix == "Paris is the capital."


def test_flare_respects_token_budget():
    lm, ret = FakeLM(lambda p: toks(" Word word word word word." * 40)), FakeRetriever()
    out = flare.run(ITEM, None, None, ret, lm=lm)
    assert len(lm.encode(out["answer"])) <= 64
    assert out["n_lm_calls"] <= flare.DEFAULTS["max_steps"]


def test_flare_pre_retrieval_option():
    lm, ret = FakeLM(lambda p: toks(" Paris.")), FakeRetriever()
    out = flare.run(ITEM, None, None, ret, lm=lm, pre_retrieval=True)
    assert ret.queries[0][0] == Q and out["n_retrieval_calls"] == 1
    assert parse(lm.prompts[0])[0].startswith("d1")


# ---------------- DRAGIN ----------------
def _dragin_script(p):
    ctx, prefix = parse(p)
    if prefix and not ctx:
        return []  # model ends the answer (EOS) when continuing after the regenerated sentence
    if ctx:
        return toks(" The capital is Paris. Extra sentence.")
    return toks(" The capital is Lyon.", ent=0.1, overrides={"Lyon.": (0.5, 3.0)})


def test_dragin_low_entropy_no_retrieval():
    lm, ret = FakeLM(lambda p: toks(" Paris.", ent=0.05)), FakeRetriever()
    out = dragin.run(ITEM, None, None, ret, lm=lm)
    assert REQUIRED <= out.keys()
    assert out["answer"] == "Paris."
    assert (out["n_retrieval_calls"], out["n_lm_calls"], out["n_attention_passes"]) == (0, 1, 1)


def test_dragin_rind_triggers_and_qfs_query():
    lm, ret = FakeLM(_dragin_script), FakeRetriever()
    out = dragin.run(ITEM, None, None, ret, lm=lm)
    # regeneration keeps only the first sentence, then DRAGIN continues without passages (EOS here)
    assert out["answer"] == "The capital is Paris."
    assert (out["n_retrieval_calls"], out["n_lm_calls"], out["n_attention_passes"]) == (1, 3, 2)
    assert parse(lm.prompts[1])[0].startswith("d1") and parse(lm.prompts[2]) == ("", "The capital is Paris.")
    query = ret.queries[0][0]
    assert "capital" in query and "France?" in query
    assert "Lyon" not in query  # hallucinated word excluded from the query
    assert not any(w in query.split() for w in ("What", "is", "the", "of"))  # function words dropped


def test_dragin_detect_values():
    lm = FakeLM(lambda p: toks(" The capital is Lyon.", overrides={"Lyon.": (0.5, 3.0)}))
    g = lm.generate("x")
    attn = lm.attention(g.ids)
    hall, prev, words, hits = dragin.detect(g, attn, "en", threshold=1.0)
    assert hall and prev == "" and words == ["The", "capital", "is", "Lyon."] and hits == [0, 0, 0, 1]
    hall, *_ = dragin.detect(g, attn, "en", threshold=2.0)  # 0.12*3*4 = 1.44 < 2
    assert not hall


def test_dragin_stopword_only_hit_still_triggers():
    lm = FakeLM(lambda p: toks(" Capital city of", overrides={"of": (0.5, 30.0)}))
    g = lm.generate("x")
    hall, _, words, hits = dragin.detect(g, lm.attention(g.ids), "en", threshold=1.0)
    assert hall and hits == [0, 0, 1]


def test_dragin_hindi_sentences_and_stopwords():
    item = {"id": "h1", "question": "फ्रांस की राजधानी क्या है?", "lang": "hi"}

    def script(p):
        ctx, _ = parse(p)
        if ctx:
            return toks(" राजधानी पेरिस है।")
        return toks(" राजधानी ल्योन है। दूसरा वाक्य।", overrides={"ल्योन": (0.4, 4.0)})

    lm, ret = FakeLM(script), FakeRetriever()
    out = dragin.run(item, None, None, ret, lm=lm)
    assert out["answer"] == "राजधानी पेरिस है।"
    q = ret.queries[0][0].split()
    assert "फ्रांस" in q and "राजधानी" in q and "ल्योन" not in q and "की" not in q


def test_byte_level_token_spans_hindi():
    s = "नमस्ते दुनिया।"
    ids = list(s.encode())
    dec = lambda x: bytes(x).decode("utf-8", errors="replace")
    text, spans = token_spans(dec, ids)
    assert text == s
    assert "".join(text[a:b] for a, b in spans) == s
    assert all(a <= b for a, b in spans) and all(spans[i][1] == spans[i + 1][0] for i in range(len(spans) - 1))


# ---------------- regressions from the hi smoke run (results/smoke/qwen2.5-7b/hi) ----------------
class _ByteLM:
    """Byte-level tokenizer (each UTF-8 byte is a token), like a BPE split inside an Indic character."""

    def encode(self, text):
        return list(text.encode())

    def decode(self, ids):
        return bytes(ids).decode("utf-8", errors="replace")


def test_truncate_query_never_starts_with_partial_indic_char():
    # hi-nat-0439: FLARE query began with '�' after left truncation cut a multi-byte character
    q = "भाषा आधार किन ताम्रपत्रों पल्लवों विभाजित"
    for n in range(5, 40):
        out = flare.truncate_query(_ByteLM(), q, n)
        assert "�" not in out and q.endswith(out)


def test_dragin_empty_regeneration_never_yields_literal_none():
    # hi-par-0422 produced answer 'None'. No code path stringifies a Python None (join_text drops falsy
    # parts, Gen.text is always a decoded str); 'None' was the model's own regenerated text. Guard the
    # code path anyway: an empty / None-ish regeneration must not turn into the string 'None'.
    def script(p):
        ctx, prefix = parse(p)
        if ctx:
            return []  # regeneration produces nothing (immediate EOS)
        if prefix:
            return []
        return toks(" The capital is Lyon.", overrides={"Lyon.": (0.5, 3.0)})

    out = dragin.run(ITEM, None, None, FakeRetriever(), lm=FakeLM(script))
    assert out["answer"] != "None" and out["n_retrieval_calls"] == 1
    from src.baselines._text import join_text
    assert join_text(None, "", "a", None) == "a"


def test_literal_none_from_model_is_passed_through_unchanged():
    # Faithfulness: if the model itself writes "None" after retrieval, the baseline reports it as is.
    def script(p):
        ctx, prefix = parse(p)
        if ctx:
            return toks(" None")
        return [] if prefix else toks(" The capital is Lyon.", overrides={"Lyon.": (0.5, 3.0)})

    out = dragin.run(ITEM, None, None, FakeRetriever(), lm=FakeLM(script))
    assert out["answer"] == "None" and out["n_lm_calls"] == 2
