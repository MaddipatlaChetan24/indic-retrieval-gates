import json
from collections import defaultdict

import numpy as np

from analysis import synthetic
from analysis.load import build_frame


def test_consistency_samples_as_dicts(tmp_path):
    """generate.py writes one row per question with samples = [{answer, tokens, ...}] (Night-2 format)."""
    synthetic.make(tmp_path, n=200)
    res = tmp_path / "results"
    model = next(p.name for p in res.iterdir() if p.is_dir())
    f = res / model / "hi" / "consistency.jsonl"
    by_id = defaultdict(list)
    for line in f.read_text().splitlines():
        r = json.loads(line)
        by_id[r["id"]].append(r)
    with open(f, "w") as out:
        for qid, rows in by_id.items():
            out.write(json.dumps(dict(id=qid, lang="hi", answer=rows[0]["answer"],
                                      samples=[dict(answer=r["answer"], tokens=r["tokens"]) for r in rows])) + "\n")
    df, _ = build_frame(res, tmp_path / "processed", model)
    g = df[(df.lang == "hi") & df.id.isin(by_id)]
    assert len(g) == len(by_id) and g["lex_inconsistency"].notna().all()
    assert np.isfinite(g["eigval_laplacian"]).all()
    assert g["lex_inconsistency"].between(0, 1).all()
