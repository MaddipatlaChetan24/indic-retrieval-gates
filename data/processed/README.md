# data/processed

Rebuild: `.venv/bin/python -m scripts.download_data && .venv/bin/python -m scripts.check_coverage && .venv/bin/python -m scripts.build_data`

`{lang}.jsonl` (en, hi, te, ta, bn), 1,000 rows each:

| subset | source | rows | splits (train/cal/test) |
|---|---|---|---|
| parallel | IndicGenBench XorQA-In (google/IndicGenBench_xorqa_in): XOR-TyDi English questions human-translated into hi/te/ta/bn | 500 | 300/100/100 |
| native (en) | NQ-open validation | 500 | 300/100/100 |
| native (te, bn) | XOR-TyDi QA, in-language-answerable questions only (answer found in native Wikipedia), train+dev | 500 | 300/100/100 |
| native (hi, ta) | IndicQA (ai4bharat/IndicQA), answered questions | 500 | 300/100/100 |

- Parallel rows are the same 500 items in every language (`parallel_id` par-0000..par-0499) with the **same split** in every language. Pool = 559 items usable in all 5 languages; 500 sampled with seed 13.
- Splits 60/20/20 per subset; seeds derived from 13 (see scripts/build_data.py).
- Filtering (scripts/sources.py `usable`): ≥1 gold answer of ≤10 whitespace tokens, yes/no answers dropped, questions deduplicated on `normalize_answer(question)`; native rows never duplicate a parallel question.
- `answers` are in the row's language. Parallel rows (all languages) also carry `answers_en` = the original English gold answers from XorQA-In. Native rows have no reliable English alias, so `answers_en` is absent there (native en rows: `answers` are already English).
- Evaluation (src/evaluate.py, analyst): the default score accepts `answers` + `answers_en` and matches across scripts via transliteration; a strict score on `answers` only is also kept. Both use `src.loaders.normalize_answer`.
- Fields beyond the contract: `question_en_source` (original | human | mt:<model> | pending_mt), `parallel_id`, `answers_en`, `src_id`, `src_split`.

## question_en
- en: the question itself.
- parallel Indic rows: human English question from XorQA-In (`oracle_question`; for its test file, the aligned English question).
- native bn rows: 7 have a human translation from XOR-TyDi's released bn-en question translations.
- other native Indic rows (hi 500, te 500, bn 493): **machine translation** with `facebook/nllb-200-distilled-1.3B` (beam 4, no sampling), from `scripts/translate.py`, run as queued GPU jobs `translate-nllb13b-{hi,te,bn}` on 2026-12-01 and merged by `scripts.build_data` (`question_en_source = "mt:facebook/nllb-200-distilled-1.3B"`). MT was also run on the parallel rows as a quality check: mean token-F1 against the human English question (normalize_answer tokens) is hi 0.821, te 0.803, bn 0.767. Tamil (dropped from the final languages) is still `pending_mt`.
- Native/parallel overlap: native rows whose human question_en equals (normalized) a parallel question_en are dropped and replaced in place, keeping the split, by a new pool item with a new id (seed 13, `scripts/build_data.py`). This happened for 2 bn rows: bn-nat-0014 (= bn-par-0111) became bn-nat-0500 (cal), and bn-nat-0148 (= bn-par-0220) became bn-nat-0501 (train). After the merge, no hi/te/bn native question_en (human or MT) equals a parallel question_en. Near-duplicates were not searched for. bn-nat-0014 appears in the bn pilot results (results/pilot), which were left unedited.

## answers_en_mt (native hi/te/bn rows)
English machine translation of each native gold alias, made with the same NLLB-1.3B settings as question MT (`scripts/translate_answers.py`, queued job `translate-answers-nllb13b-hi-te-bn`). Answers that are only digits/punctuation are not translated; their digits are mapped to ASCII. `answers_en` stays reserved for human English aliases. The field appears once the job has run and `scripts.build_data` has been rerun.

## Gold-answer flags (`gold_flag`, `gold_note`)
All 500 parallel items were reviewed using `question_en` + `answers_en`; the verdict applies to that `parallel_id` in every language. Native rows: `gold_flag = "unreviewed"`. No rows were removed.
- **wrong**: gold is factually incorrect by widely known facts, or does not answer the question (wrong answer type, e.g. a place for "when", a language for "birthplace"; truncated or nonsensical gold).
- **ambiguous**: question time-sensitive ("current", outdated figures), unit/granularity mismatch, several valid answers with gold covering one, ill-posed or false-presupposition question, gold formatted as a list/clause, or a doubtful claim we could not verify.
- **ok**: none of the above. Many "ok" items (obscure local facts, film credits, dates) were not independently verified.

Counts: ok 302, ambiguous 134, wrong 64 (of 500). **These flags are AI-agent judgments from general knowledge, not source-verified.** Judgments: data/annotations/gold_flags_parallel_judgments.py → `scripts/gold_flags.py` → gold_flags_parallel.csv (all 500) and gold_flags_spotcheck.csv (10 per flag, seed 13, `user_verdict` column for human verification; filled by MC on 3 Dec 2026: 28/30 agree, par-0112 and par-0412 judged ok). An earlier 30-item audit (gold_audit_parallel.csv) agrees with these flags on all 30 items.

## Known data issues
- XorQA-In te/bn **test** files give a placeholder translated answer (te "అని" ×237, bn "যে" ×302) for many rows; any translated answer repeated >20 times in one file is treated as missing, so those items are excluded from the parallel pool.
- IndicQA is SQuAD-style reading comprehension: some questions are context-dependent (underspecified without the passage). hi/ta native rows are therefore noisier than te/bn native rows (XOR-TyDi, information-seeking).
- XorQA-In items come from XOR-TyDi *cross-lingual* questions (answer was in English Wikipedia, not native Wikipedia), so native-language BM25 may help them less than native rows. Report results per subset.
- MKQA has no Indic language; MIRACL has no short answers and no Tamil.

`to_translate/{lang}.jsonl`: MT input. `translations/{lang}.jsonl`: MT output (after the queue jobs run).
