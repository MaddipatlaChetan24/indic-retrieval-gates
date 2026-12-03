"""Synthetic results in the exact INTERFACES.md row schema, for testing the pipeline ONLY.

    python -m analysis.synthetic --out analysis/_synthetic [--n 300] [--pilot]
    python -m analysis.make_all --results analysis/_synthetic/results --data analysis/_synthetic/processed \
        --out analysis/_synthetic_out

Planted effects (so tests can check the pipeline recovers them): Indic languages are overconfident
(lower entropy at equal knowledge, weaker entropy-correctness link), the hidden-state direction is partially
rotated in Indic languages, and retrieval helps less often in English. NEVER write into results/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
# lang: (knowledge mean, retrieval quality, entropy scale (overconfidence), entropy-signal strength, probe alignment)
LANGS = {"en": (0.6, 0.70, 1.0, 1.0, 1.0), "hi": (-0.3, 0.60, 0.55, 0.6, 0.6),
         "te": (-0.6, 0.55, 0.5, 0.5, 0.5), "ta": (-0.5, 0.55, 0.5, 0.55, 0.5)}
MODELS = {"qwen2.5-7b": 0.0, "qwen2.5-1.5b": -0.7}
D_HIDDEN = 32


def _sig(x):
    return 1 / (1 + np.exp(-x))


def _guard(out: Path):
    out = out.resolve()
    if out == (REPO / "results") or (REPO / "results") in out.parents:
        raise SystemExit("refusing to write synthetic data into results/")


def make(out: Path, n: int = 300, models=tuple(MODELS), langs=tuple(LANGS), seed: int = 13,
         drop_translated=(), with_baseline=True, with_consistency=True):
    out = Path(out)
    _guard(out)
    rng = np.random.default_rng(seed)
    (out / "results").mkdir(parents=True, exist_ok=True)
    (out / "SYNTHETIC").write_text("synthetic pipeline-test data; never report\n")
    w_en = rng.normal(size=D_HIDDEN); w_en /= np.linalg.norm(w_en)
    w_ot = rng.normal(size=D_HIDDEN); w_ot -= w_ot @ w_en * w_en; w_ot /= np.linalg.norm(w_ot)
    for lang in langs:
        mu, rq, escale, estr, palign = LANGS[lang]
        ids = [f"syn-{lang}-{i:04d}" for i in range(n)]
        perm = rng.permutation(n)
        split = np.where(perm < 0.6 * n, "train", np.where(perm < 0.8 * n, "cal", "test"))
        pdir = out / "processed"
        pdir.mkdir(parents=True, exist_ok=True)
        meta = [dict(id=i, question=f"[{lang}] question {k} who is entity {k}?", question_en=f"Who is entity {k}?",
                     answers=[f"gold{k} answer"], answers_en=[f"gold{k} answer"] if k % 2 else [],
                     **({"answers_en_mt": [f"gold{k} answer"]} if (k % 2 == 0 and lang != "en") else {}), lang=lang, subset="parallel" if k % 2 else "native",
                     split=str(split[k]), source="synthetic") for k, i in enumerate(ids)]
        with open(pdir / f"{lang}.jsonl", "w") as f:
            f.writelines(json.dumps(m, ensure_ascii=False) + "\n" for m in meta)
        base_know = rng.normal(mu, 1.2, n)
        retr_ok = rng.random(n) < rq
        for model, shift in MODELS.items():
            if model not in models:
                continue
            ldir = out / "results" / model / lang
            ldir.mkdir(parents=True, exist_ok=True)
            know = base_know + shift
            cb_ok = rng.random(n) < _sig(1.6 * know)
            rag_ok = np.where(retr_ok, rng.random(n) < 0.85, cb_ok & (rng.random(n) < 0.75))
            tr_ok = rng.random(n) < _sig(1.6 * (know + 0.8))
            # observed uncertainty: noisy, attenuated (estr) and shrunk (escale = overconfidence) outside English
            u = estr * (-1.2 * np.where(cb_ok, 1, -1) - 0.6 * know) + rng.normal(0, 1.0, n)
            ent_mean = escale * np.log1p(np.exp(0.8 + 0.7 * u))
            w = palign * w_en + np.sqrt(1 - palign ** 2) * w_ot
            hid = (np.outer(np.where(cb_ok, -1.0, 1.0) * 1.0 + 0.8 * ~retr_ok, w) * 0.8
                   + rng.normal(0, 1.0, (n, D_HIDDEN)) + (0 if lang == "en" else 0.5))
            np.save(ldir / "hidden.npy", hid.astype(np.float16))
            rows = {"closed_book": [], "translated": [], "rag": [], "consistency": []}
            for k, qid in enumerate(ids):
                L = int(rng.integers(3, 9))
                ent = np.clip(rng.normal(ent_mean[k], 0.3 * escale, L), 0.01, None)
                lp = -np.clip(0.6 * ent + rng.normal(0, 0.05, L), 0.001, None)
                gold = meta[k]["answers"]
                common = dict(id=qid, lang=lang, model=model, question=meta[k]["question"], answers=gold)
                ans = gold[0] if cb_ok[k] else f"wrong{rng.integers(1000)} guess"
                rows["closed_book"].append(dict(common, **{"pass": "closed_book"}, answer=ans, tokens=ans.split() + ["<eos>"] * (L - 2),
                    token_logprobs=lp.round(4).tolist(), token_entropy=ent.round(4).tolist(),
                    latency_s=round(float(rng.gamma(4, 0.1)), 3), n_retrieval_calls=0, n_lm_calls=1))
                tans = gold[0] if tr_ok[k] else f"wrong{rng.integers(1000)} guess"
                rows["translated"].append(dict(common, **{"pass": "translated"}, question=meta[k]["question_en"], answer=tans,
                    tokens=tans.split(), token_logprobs=[-0.1] * 2, token_entropy=[0.2] * 2,
                    latency_s=round(float(rng.gamma(4, 0.1)), 3), n_retrieval_calls=0, n_lm_calls=1))
                rans = gold[0] if rag_ok[k] else f"wrong{rng.integers(1000)} guess"
                rows["rag"].append(dict(common, **{"pass": "rag"}, answer=rans, tokens=rans.split(), token_logprobs=[-0.2] * 2,
                    token_entropy=[0.3] * 2, latency_s=round(float(rng.gamma(10, 0.1)), 3), n_retrieval_calls=1,
                    n_lm_calls=1, passages=[f"doc{lang}{k}_{j}" for j in range(5)]))
                if with_consistency and split[k] == "test":
                    for s in range(5):
                        sa = gold[0] if rng.random() < _sig(1.6 * know[k]) else f"wrong{rng.integers(5)} guess"
                        rows["consistency"].append(dict(common, **{"pass": "consistency"}, sample_idx=s, answer=sa,
                            tokens=sa.split(), token_logprobs=[], token_entropy=[], latency_s=0.4,
                            n_retrieval_calls=0, n_lm_calls=1))
            if lang == "en" or lang in drop_translated:
                rows.pop("translated")  # en: no translation pass; also exercises the missing-pass path
            if not with_consistency:
                rows.pop("consistency")
            for p, rs in rows.items():
                with open(ldir / f"{p}.jsonl", "w") as f:
                    f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rs)
            if with_baseline and model == models[0]:
                test_ids = [i for i, s in zip(ids, split) if s == "test"][:40]
                with open(ldir / "baseline_flare.jsonl", "w") as f:
                    for qid in test_ids:
                        k = ids.index(qid)
                        nr = int(rng.integers(0, 3))
                        ok = rag_ok[k] if nr else cb_ok[k]
                        a = meta[k]["answers"][0] if ok else "wrong flare"
                        f.write(json.dumps(dict(id=qid, lang=lang, model=model, **{"pass": "baseline:flare"},
                                question=meta[k]["question"], answers=meta[k]["answers"], answer=a, n_retrieval_calls=nr,
                                n_lm_calls=1 + nr, latency_s=0.5 + nr)) + "\n")
            (ldir / "config.yaml").write_text(f"synthetic: true\nseed: {seed}\nmodel: {model}\nlang: {lang}\nn: {n}\n")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="analysis/_synthetic")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--pilot", action="store_true", help="50 q/lang, one model, te without translated pass")
    a = ap.parse_args(argv)
    if a.pilot:
        make(Path(a.out), n=50, models=("qwen2.5-7b",), drop_translated=("te",))
    else:
        make(Path(a.out), n=a.n)
    print(f"synthetic data in {a.out}")


if __name__ == "__main__":
    main()
