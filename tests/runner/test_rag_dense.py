"""rag_dense pass: bge-m3 rerank ordering, multi-split item selection, config fields (no model load)."""
import numpy as np

from src import generate as G
from src import rerank as R


def _fake_encode(texts):
    # query "q" -> e0; passages are scored by the number in their title
    vecs = []
    for t in texts:
        if t == "q":
            v = np.array([1.0, 0.0])
        else:
            s = float(t.split("\n")[0])
            v = np.array([s, np.sqrt(max(0.0, 1 - s * s))])
        vecs.append(v / np.linalg.norm(v))
    return np.stack(vecs)


def test_rerank_orders_by_cosine_and_keeps_bm25_rank():
    cands = [{"docid": f"d{i}", "title": str(s), "text": "x", "score": 10 - i}
             for i, s in enumerate([0.1, 0.9, 0.5, 0.9, 0.3])]
    out = R.rerank("q", cands, 3, _fake_encode)
    assert [h["docid"] for h in out] == ["d1", "d3", "d2"]  # tie at 0.9 keeps BM25 order
    assert [h["bm25_rank"] for h in out] == [2, 4, 3]
    assert out[0]["bm25_score"] == 9 and abs(out[0]["score"] - 0.9) < 1e-6
    assert R.rerank("q", [], 5, _fake_encode) == []


def test_passage_text_is_title_and_text():
    assert R.passage_text({"title": "T", "text": "body"}) == "T\nbody"


def test_select_items_multi_split():
    items = G.select_items({"lang": "hi", "split": "cal,test"})
    assert {r["split"] for r in items} == {"cal", "test"}
    assert len(items) == len([r for r in G.select_items({"lang": "hi"}) if r["split"] in ("cal", "test")])
    smoke = G.select_items({"lang": "hi", "split": "cal,test", "n": 5})
    assert len(smoke) == 5 and {r["id"] for r in smoke} <= {r["id"] for r in items}
    assert [r["id"] for r in G.select_items({"lang": "hi", "split": "test"})] == \
        [r["id"] for r in items if r["split"] == "test"]


def test_dense_config_fields():
    c = G._dense_config({"lang": "bn", "rerank_candidates": 50})
    assert c["retriever"] == "bm25+bge-m3" and c["rerank_candidates"] == 50
    assert c["rerank_cache"].endswith("bge_m3_rerank/bn.jsonl")
    assert G._dense_config({"lang": "en"})["rerank_candidates"] == G.RERANK_CANDIDATES


def test_gold_filter_ok_matches_analysis_rule():
    items = G.select_items({"lang": "te", "split": "cal,test", "gold_filter": "ok"})
    assert all(r["gold_flag"] == "ok" or (r["subset"] == "native" and r["gold_flag"] == "unreviewed")
               for r in items)
    allr = G.select_items({"lang": "te", "split": "cal,test"})
    assert len(items) == sum(r["gold_flag"] == "ok" or (r["subset"] == "native" and r["gold_flag"] == "unreviewed")
                             for r in allr)


def test_xret_rows_share_english_query():
    rows = {l: {r["parallel_id"]: r for r in G.select_items({"lang": l, "split": "cal,test", "subset": "parallel"})}
            for l in ("en", "hi")}
    assert rows["en"].keys() == rows["hi"].keys()
    assert all(rows["en"][k]["question_en"] == rows["hi"][k]["question_en"] for k in rows["en"])
    assert all(r["question_en"] == r["question"] for r in rows["en"].values())  # en: same query as rag
