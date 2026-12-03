"""Coverage of candidate QA sources for en/hi/te/ta/bn -> results/coverage.csv.

    .venv/bin/python -m scripts.download_data && .venv/bin/python -m scripts.check_coverage

Columns: dataset, lang, covered, n_questions (train+dev(+test) we can read), n_with_gold_answer
(>=1 non-empty gold answer), n_usable (scripts.sources.usable: short non-yes/no answer, deduped;
XOR-TyDi: in-language-answerable only), pyserini_bm25_index (prebuilt MIRACL Lucene index for that
language, from pyserini's own index registry), notes.
"""
import os
from pathlib import Path

import pandas as pd

from scripts import sources as S

os.environ.setdefault("JAVA_HOME", "/opt/homebrew/opt/openjdk@21/libexec/openjdk.jdk/Contents/Home")
LANGS = ["en", "hi", "te", "ta", "bn"]
OUT = Path(__file__).resolve().parent.parent / "results" / "coverage.csv"


def miracl_index(lang):
    try:
        from pyserini.prebuilt_index_info import TF_INDEX_INFO
    except Exception as e:  # pragma: no cover
        return f"unknown ({type(e).__name__})"
    name = f"miracl-v1.0-{lang}"
    return name if name in TF_INDEX_INFO else "none"


def n_answered(rows):
    return sum(1 for r in rows if any(str(a).strip() for a in r["answers"]))


def main():
    out = []
    idx = {l: miracl_index(l) for l in LANGS}

    def add(ds, lang, rows, usable_rows, notes=""):
        out.append(dict(dataset=ds, lang=lang, covered=bool(rows), n_questions=len(rows),
                        n_with_gold_answer=n_answered(rows), n_usable=len(usable_rows),
                        pyserini_bm25_index=idx[lang], notes=notes))

    for l in LANGS:
        rows = S.xor_tydi(l) if l in ("bn", "te") else []
        inl = [r for r in rows if r["in_language"]]
        add("XOR-TyDi QA", l, rows, S.usable(inl),
            f"in-language answerable={len(inl)}; usable incl. cross-lingual={len(S.usable(rows))}; "
            f"human EN translations (train, cross-lingual only)={len(S.xor_tydi_human_translations(l))}"
            if rows else "language not in XOR-TyDi")
    for l in LANGS:
        n = S.miracl_topics(l)
        out.append(dict(dataset="MIRACL", lang=l, covered=n > 0, n_questions=n, n_with_gold_answer=0,
                        n_usable=0, pyserini_bm25_index=idx[l],
                        notes="retrieval topics + relevance judgments only; no short answers" if n
                        else "language not in MIRACL (no Tamil collection -> no prebuilt BM25 index)"
                        if l == "ta" else "language not in MIRACL"))
    for l in LANGS:
        rows = S.indicqa(l)
        add("IndicQA", l, rows, S.usable(rows),
            "SQuAD-style RC from native Wikipedia; some questions context-dependent" if rows
            else "language not in IndicQA")
    for l in LANGS:
        rows = S.mkqa(l)
        add("MKQA", l, rows, S.usable(rows), "" if rows else "language not in MKQA (26 langs, no Indic)")
    for l in LANGS:
        rows = S.xorqa_in(l)
        add("IndicGenBench XorQA-In", l, rows, S.usable(rows),
            "parallel en/hi/te/ta/bn, human-translated from XOR-TyDi English; human question_en"
            + ("; test-file translated answers contain a placeholder for many rows -> those rows unusable"
               if l in ("te", "bn") else ""))
    rows = S.nq_open()
    add("NQ-open (validation)", "en", rows, S.usable(rows), "English native reference")

    df = pd.DataFrame(out)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(df.to_string(index=False))

    # per-language summary for the language decision
    print("\nPer-language usable (native open-domain + XorQA-In parallel):")
    par_keys = None
    for l in LANGS:
        ks = {r["key"] for r in S.usable(S.xorqa_in(l))}
        par_keys = ks if par_keys is None else par_keys & ks
    for l in LANGS:
        nat = df[(df.lang == l) & df.dataset.isin(["XOR-TyDi QA", "IndicQA", "NQ-open (validation)"])].n_usable.sum()
        print(f"  {l}: native usable={nat}, parallel aligned in all 5 langs={len(par_keys)}, "
              f"total={nat + len(par_keys)}, MIRACL BM25 index={idx[l]}")


if __name__ == "__main__":
    main()
