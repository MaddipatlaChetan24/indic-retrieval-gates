"""Build data/processed/{lang}.jsonl (contract: src/INTERFACES.md).

    .venv/bin/python -m scripts.build_data            # all 5 languages
    .venv/bin/python -m scripts.build_data --langs en hi te bn

Per language: N_PARALLEL parallel rows (IndicGenBench XorQA-In, the SAME questions and the SAME
split in every language, aligned by parallel_id) + N_NATIVE native rows
(en: NQ-open validation; te/bn: XOR-TyDi in-language-answerable; hi/ta: IndicQA).
Splits 60/20/20 (train/cal/test) per subset, seed 13. Questions deduplicated (normalize_answer).

question_en: en -> the question itself; parallel -> human English question (XorQA-In);
native Indic -> data/processed/translations/{lang}.jsonl (written by scripts/translate.py, a
queued GPU job) if present, else null with question_en_source="pending_mt".
Rows needing translation are listed in data/processed/to_translate/{lang}.jsonl.
"""
import argparse
import json
import random
import unicodedata
from pathlib import Path

from scripts import sources as S
from src.loaders import normalize_answer

SEED = 13
N_PARALLEL, N_NATIVE = 500, 500
LANGS = ["en", "hi", "te", "ta", "bn"]
NATIVE_SOURCE = {"en": "nq_open", "hi": "indicqa", "ta": "indicqa", "te": "xor_tydi", "bn": "xor_tydi"}
OUT = Path(__file__).resolve().parent.parent / "data" / "processed"


def write_atomic(path, text):
    """Write to a temp file in the same dir, then os.replace (readers never see a partial file)."""
    import os
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def split_labels(n, rng):
    labels = ["train"] * round(0.6 * n) + ["cal"] * round(0.2 * n)
    labels += ["test"] * (n - len(labels))
    rng.shuffle(labels)
    return labels


def parallel_pool():
    """Items present (with usable answers) in all 5 languages, keyed by (title, context, en answers)."""
    per = {l: {r["key"]: r for r in S.usable(S.xorqa_in(l))} for l in LANGS}
    keys = set.intersection(*(set(d) for d in per.values()))
    en_q = {k: per["en"][k]["question"] for k in keys}
    seen, pool = set(), []  # dedup on the English question
    for k in sorted(keys, key=lambda k: (k[0], k[1], k[2])):
        q = normalize_answer(en_q[k])
        if q in seen:
            continue
        seen.add(q)
        pool.append(k)
    return per, pool


def native_pool(lang):
    src = NATIVE_SOURCE[lang]
    if src == "nq_open":
        rows = S.nq_open()
    elif src == "indicqa":
        rows = S.indicqa(lang)
    else:
        rows = [r for r in S.xor_tydi(lang) if r["in_language"]]
    return src, S.usable(rows)


def load_translations(lang):
    p = OUT / "translations" / f"{lang}.jsonl"
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f) if r.get("question_en")}


def load_gold_flags():
    """parallel_id -> (gold_flag, gold_note) from data/processed/gold_flags_parallel.csv (scripts/gold_flags.py)."""
    import csv
    p = OUT / "gold_flags_parallel.csv"
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        return {r["parallel_id"]: (r["gold_flag"], r["gold_note"]) for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=LANGS)
    args = ap.parse_args()

    per, pool = parallel_pool()
    rng = random.Random(SEED)
    par_keys = rng.sample(pool, N_PARALLEL)
    par_split = split_labels(N_PARALLEL, random.Random(SEED + 1))
    print(f"parallel pool aligned in {LANGS}: {len(pool)} -> sampled {N_PARALLEL}")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "to_translate").mkdir(exist_ok=True)
    for lang in args.langs:
        trans = load_translations(lang)
        flags = load_gold_flags()
        ans_p = OUT / "translations" / f"{lang}_answers.jsonl"
        ans_mt = {r["id"]: r for r in map(json.loads, open(ans_p, encoding="utf-8"))} if ans_p.exists() else {}
        rows = []
        for i, (k, split) in enumerate(zip(par_keys, par_split)):
            r = per[lang][k]
            q_en = per["en"][k]["question"]  # human English question (oracle) for this item
            rows.append(dict(id=f"{lang}-par-{i:04d}", question=r["question"], question_en=q_en,
                             question_en_source="original" if lang == "en" else "human",
                             answers=r["answers"], answers_en=per["en"][k]["answers"], lang=lang,
                             subset="parallel", split=split, source="indicgenbench_xorqa_in",
                             parallel_id=f"par-{i:04d}", src_split=r["src_split"]))
            if flags:
                rows[-1]["gold_flag"], rows[-1]["gold_note"] = flags[f"par-{i:04d}"]
        par_q = {normalize_answer(r["question"]) for r in rows}

        src, nat = native_pool(lang)
        nat = [r for r in nat if normalize_answer(r["question"]) not in par_q]
        human = S.xor_tydi_human_translations(lang) if src == "xor_tydi" else {}
        rng_l = random.Random(f"{SEED}-{lang}")
        take = rng_l.sample(nat, min(N_NATIVE, len(nat)))
        nsplit = split_labels(len(take), random.Random(f"{SEED}-{lang}-split"))
        # Drop native rows that are the same question as a parallel item (identical normalized human
        # question_en; XorQA-In re-translates XOR-TyDi questions, so Indic text differs). Each dropped row is
        # replaced in place by a fresh pool item (seed 13) with a NEW id (>= N_NATIVE) and the SAME split,
        # so no other row changes and old results for the dropped id cannot be mistaken for the new row.
        par_en = {normalize_answer(r["question_en"]) for r in rows}
        ids = [f"{lang}-nat-{i:04d}" for i in range(len(take))]
        nhq = lambda r: human.get(unicodedata.normalize("NFC", " ".join(r["question"].split())))
        used = {id(r) for r in take}
        spare = [r for r in nat if id(r) not in used and not (nhq(r) and normalize_answer(nhq(r)) in par_en)]
        rng_rep = random.Random(f"{SEED}-{lang}-replace")
        next_id = len(take)
        for i, r in enumerate(take):
            if nhq(r) and normalize_answer(nhq(r)) in par_en:
                new = spare.pop(rng_rep.randrange(len(spare)))
                print(f"{lang}: dropped {ids[i]} (= parallel question '{nhq(r)}') -> {lang}-nat-{next_id:04d}")
                take[i], ids[i] = new, f"{lang}-nat-{next_id:04d}"
                next_id += 1
        for rid, r, split in zip(ids, take, nsplit):
            row = dict(id=rid, question=r["question"], lang=lang, answers=r["answers"],
                       subset="native", split=split, source=src, src_id=r["src_id"])
            hq = human.get(unicodedata.normalize("NFC", " ".join(r["question"].split())))
            if lang == "en":
                row.update(question_en=r["question"], question_en_source="original")
            elif hq:
                row.update(question_en=hq, question_en_source="human")
            elif rid in trans and trans[rid]["question"] == r["question"]:
                row.update(question_en=trans[rid]["question_en"],
                           question_en_source=f"mt:{trans[rid]['mt_model']}")
            else:
                row.update(question_en=None, question_en_source="pending_mt")
            if flags:
                row.update(gold_flag="unreviewed", gold_note="")
            if r["answers"] and rid in ans_mt and ans_mt[rid]["answers"] == r["answers"]:
                row["answers_en_mt"] = ans_mt[rid]["answers_en_mt"]  # MT of gold aliases (scripts/translate_answers.py)
            rows.append(row)

        # final safety: unique ids and unique normalized questions within the file
        assert len({r["id"] for r in rows}) == len(rows)
        assert len({normalize_answer(r["question"]) for r in rows}) == len(rows), lang
        write_atomic(OUT / f"{lang}.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        if lang != "en":  # MT input: every Indic row (parallel rows let us score MT vs human)
            write_atomic(OUT / "to_translate" / f"{lang}.jsonl", "".join(
                json.dumps({"id": r["id"], "lang": lang, "question": r["question"],
                            "question_en_human": r["question_en"] if r["question_en_source"] == "human" else None},
                           ensure_ascii=False) + "\n" for r in rows))
        c = {}
        for r in rows:
            c[(r["subset"], r["split"])] = c.get((r["subset"], r["split"]), 0) + 1
        pend = sum(r["question_en_source"] == "pending_mt" for r in rows)
        print(f"{lang}: {len(rows)} rows (native pool {len(nat)}), {dict(sorted(c.items()))}, "
              f"question_en pending_mt={pend}")


if __name__ == "__main__":
    main()
