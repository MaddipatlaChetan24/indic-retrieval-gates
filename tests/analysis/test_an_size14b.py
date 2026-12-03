"""analysis/size14b.py on synthetic data: a partial model (cal+test rows only) is excluded from the full pipeline's
discovery, compared on matched ids, and a copy of a full model reproduces that model's numbers exactly."""
import json
import shutil
import warnings

import numpy as np
import pandas as pd
import pytest

from analysis import size14b as S
from analysis.load import discover, read_jsonl
from analysis.synthetic import make
from src.conformal import crc_threshold


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    root = tmp_path_factory.mktemp("s14")
    make(root, n=160, models=("qwen2.5-7b", "qwen2.5-1.5b"), langs=("en", "hi"), with_baseline=False, with_consistency=False)
    res, data = root / "results", root / "processed"
    split = {r["id"]: r["split"] for l in ("en", "hi") for r in read_jsonl(data / f"{l}.jsonl")}
    for l in ("en", "hi"):  # fake 14B = 7B restricted to cal+test rows (as the real 14B run)
        src, dst = res / "qwen2.5-7b" / l, res / S.PARTIAL / l
        dst.mkdir(parents=True)
        cb = read_jsonl(src / "closed_book.jsonl")
        keep = [i for i, r in enumerate(cb) if split[r["id"]] != "train"]
        ids = {cb[i]["id"] for i in keep}
        for p in ("closed_book", "rag", "translated"):
            if (src / f"{p}.jsonl").exists():
                rows = [r for r in read_jsonl(src / f"{p}.jsonl") if r["id"] in ids]
                (dst / f"{p}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        np.save(dst / "hidden.npy", np.load(src / "hidden.npy")[keep])
        shutil.copy(src / "config.yaml", dst / "config.yaml")
    return res, data


def test_partial_model_excluded_from_full_pipeline(synth):
    res, _ = synth
    assert S.PARTIAL not in discover(res)
    assert S.PARTIAL in discover(res, include_partial=True)
    assert S.available(res)


def test_matched_rows_and_copy_reproduces(synth):
    res, data = synth
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        frames, _ = S.load_matched(res, data)
        t = S.table(frames, n_boot=50, n_boot_diff=200)
    assert set(frames) == {"qwen2.5-7b", "qwen2.5-1.5b", S.PARTIAL}
    for l in ("en", "hi"):
        ids = [set(f.id[f.lang == l]) for f in frames.values()]
        assert ids[0] == ids[1] == ids[2] and len(ids[0]) > 0
        assert all(set(f.split[f.lang == l]) <= {"cal", "test"} for f in frames.values())
    num = [c for c in t.columns if t[c].dtype.kind == "f"]
    a = t[t.model == "qwen2.5-7b"].set_index("lang")[num]
    b = t[t.model == S.PARTIAL].set_index("lang")[num]
    pd.testing.assert_frame_equal(a, b)
    assert t[t.lang == "en"].filter(like="diff_").isna().all().all()
    assert t[t.lang == "hi"]["diff_maxent_gain"].notna().all()


def test_crc_and_rates(synth):
    res, data = synth
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        frames, _ = S.load_matched(res, data)
    g = frames["qwen2.5-7b"]
    g = g[g.lang == "hi"]
    r = S.cell(g, n_boot=20)
    cal, te = g[g.split == "cal"], g[g.split == "test"]
    tau = crc_threshold(cal.max_entropy, cal.helps.astype(bool), S.ALPHA, "fnr")
    ret = te.max_entropy.to_numpy() > tau
    assert r["crc_budget"] == pytest.approx(ret.mean())
    assert r["crc_acc"] == pytest.approx(np.where(ret, te.rag_in_acc, te.cb_in_acc).mean())
    assert r["helps"] + r["hurts"] + r["wasted"] + r["useless"] == pytest.approx(1.0)
    assert r["n_cal"] + r["n_test"] == r["n"] == len(g)


def test_skipped_without_partial(tmp_path):
    make(tmp_path, n=60, models=("qwen2.5-7b",), langs=("en",), with_baseline=False, with_consistency=False)
    assert not S.available(tmp_path / "results")
    assert S.run(tmp_path / "results", tmp_path / "processed", tmp_path / "out").empty
