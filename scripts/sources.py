"""Readers for the raw QA sources (shared by check_coverage.py and build_data.py).

Each reader returns a list of dicts: question, answers (list[str], in the question's language),
plus source-specific fields. `usable()` applies the single filtering rule used everywhere.
"""
import ast
import gzip
import json
from pathlib import Path

from src.loaders import normalize_answer

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
MAX_ANSWER_TOKENS = 10
PLACEHOLDER_MIN = 20  # see xorqa_in()  # short-answer QA: drop gold answers longer than this (whitespace tokens)


def _clean_answers(answers):
    out = []
    for a in answers:
        a = " ".join(str(a).split())
        if a and len(a.split()) <= MAX_ANSWER_TOKENS and a.lower() not in ("yes", "no") \
                and normalize_answer(a) and a not in out:
            out.append(a)
    return out


def usable(rows):
    """Keep rows with >=1 short non-yes/no answer; dedup on normalized question (first wins)."""
    seen, out = set(), []
    for r in rows:
        ans = _clean_answers(r["answers"])
        key = normalize_answer(r["question"])
        if not ans or not key or key in seen:
            continue
        seen.add(key)
        out.append({**r, "answers": ans})
    return out


def _jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


# ---- XOR-TyDi QA (native, open-retrieval; bn/te of our languages) --------------------------
def xor_tydi(lang):
    """All XOR-TyDi train+dev questions for lang with gold answers in lang (xor_full).
    in_language=True when the answer was found in the native Wikipedia (not in eng_span files)."""
    d = RAW / "xor_tydi"
    cross = {r["id"] for f in ["xor_train_retrieve_eng_span.jsonl", "xor_dev_retrieve_eng_span_v1_1.jsonl"]
             for r in _jsonl(d / f)}
    rows = []
    for f, split in [("xor_dev_full_v1_1.jsonl", "dev"), ("xor_train_full.jsonl", "train")]:
        for r in _jsonl(d / f):
            if r["lang"].strip() != lang:
                continue
            rows.append({"src_id": f"xortydi-{split}-{r['id']}", "question": r["question"],
                         "answers": r["answers"], "in_language": r["id"] not in cross})
    return rows


def xor_tydi_human_translations(lang):
    """Map NFC/space-normalised question -> human English translation (train only, released by XOR-TyDi)."""
    import unicodedata
    base = RAW / "xor_tydi" / f"trans_{lang}" / f"{lang}-en"
    if not base.exists():
        return {}
    norm = lambda s: unicodedata.normalize("NFC", " ".join(s.split()))
    src = (base / f"{lang}.txt").read_text(encoding="utf-8").splitlines()
    tgt = (base / "en.txt").read_text(encoding="utf-8").splitlines()
    return {norm(a): b.strip() for a, b in zip(src, tgt)}


# ---- IndicQA (native, SQuAD-style RC from native Wikipedia) ----------------------------------
def indicqa(lang):
    p = RAW / "indicqa" / f"indicqa.{lang}.json"
    if not p.exists():
        return []
    data = json.load(open(p, encoding="utf-8"))["data"]
    rows = []
    for art in data:
        for par in art["paragraphs"]:
            for qa in par["qas"]:
                rows.append({"src_id": f"indicqa-{qa.get('id')}", "question": qa["question"],
                             "answers": [a["text"] for a in qa["answers"]]})
    return rows


# ---- IndicGenBench XorQA-In (parallel en/hi/te/ta/bn; human-translated from XOR-TyDi English) --
def _ans_list(x):
    if isinstance(x, str):
        x = ast.literal_eval(x)
    return [a["text"] for a in x]


def xorqa_in(lang):
    """Rows keyed by `key` (title, context, English answers) so they align across languages.
    answers = answers in `lang` (translated_answers); answers_en = original English answers.
    question_en = human English question (oracle_question; for the test file, the en file's question)."""
    d = RAW / "indicgenbench_xorqa"
    rows = []
    for split in ["train", "dev", "test"]:
        p = d / f"xorqa_{lang}_{split}.json"
        if not p.exists():
            continue
        for e in json.load(open(p, encoding="utf-8"))["examples"]:
            ans_en = _ans_list(e["answers"])
            rows.append({"key": (e["title"], e["context"], tuple(ans_en)), "src_split": split,
                         "question": e["question"], "question_en": e.get("oracle_question") or None,
                         "answers": _ans_list(e["translated_answers"]) if lang != "en" else ans_en,
                         "answers_en": ans_en})
    # Known defect: te/bn test files carry a placeholder translated answer ("అని" x237, "যে" x302,
    # i.e. "that") for many rows. Any translated answer repeated > PLACEHOLDER_MIN times within one
    # (lang, split) file is treated as missing -> row unusable.
    from collections import Counter
    for split in {r["src_split"] for r in rows}:
        c = Counter(a for r in rows if r["src_split"] == split for a in r["answers"])
        bad = {a for a, n in c.items() if n > PLACEHOLDER_MIN} if lang != "en" else set()
        for r in rows:
            if r["src_split"] == split and bad & set(r["answers"]):
                r["answers"] = [a for a in r["answers"] if a not in bad]
    return rows


# ---- NQ-open (English native) ------------------------------------------------------------------
def nq_open():
    import pandas as pd
    df = pd.read_parquet(RAW / "nq_open" / "validation.parquet")
    return [{"src_id": f"nqopen-val-{i}", "question": q, "answers": list(a)}
            for i, (q, a) in enumerate(zip(df["question"], df["answer"]))]


# ---- MKQA (coverage only) ----------------------------------------------------------------------
def mkqa(lang):
    with gzip.open(RAW / "mkqa" / "mkqa.jsonl.gz", "rt", encoding="utf-8") as f:
        first = json.loads(f.readline())
        if lang not in first["queries"]:
            return []
        f.seek(0)
        rows = []
        for line in f:
            r = json.loads(line)
            ans = [a["text"] for a in r["answers"][lang] if a.get("text")] + \
                  [x for a in r["answers"][lang] for x in a.get("aliases", [])]
            rows.append({"question": r["queries"][lang], "answers": ans})
        return rows


# ---- MIRACL (retrieval topics: no short answers) -----------------------------------------------
def miracl_topics(lang):
    n = 0
    for s in ["train", "dev"]:
        p = RAW / "miracl" / lang / f"topics.{s}.tsv"
        if p.exists():
            n += sum(1 for x in open(p, encoding="utf-8") if x.strip())
    return n
