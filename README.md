# Evaluating Retrieval Gain and Uncertainty-Based Adaptive Retrieval in Low-Resource Indic Question Answering

Code and evaluation data for *Evaluating Retrieval Gain and Uncertainty-Based Adaptive Retrieval in Low-Resource Indic Question Answering* (Frontiers in Artificial Intelligence, submitted).

The study asks whether cheap uncertainty signals that decide *when* a language model should retrieve still work
when the question is in Hindi, Telugu or Bengali instead of English, and whether a per-language conformal
threshold restores a controlled missed-gain rate. Three models (Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct,
Qwen2.5-1.5B-Instruct; 4-bit MLX) on 802 questions per language, plus Qwen2.5-14B-Instruct on the 313
calibration and test questions per language for a size check; BM25 over MIRACL. FLARE and DRAGIN are evaluated at
published and tuned thresholds (`src/baselines/tune_thresholds.py`).

**Data and model outputs:** [doi.org/10.5281/zenodo.24765665](https://doi.org/10.5281/zenodo.24765665)
(`indic-retrieval-gates-data-v1.tar.gz`, 212 MB, CC BY-NC-SA 4.0; source datasets keep their own licences).
Extract it in the repository root to get `results/`, `data/processed/` and the analysis tables; check files
against `MANIFEST.sha256`.

## Layout

```
src/          generation (mlx-lm), retrieval (BM25/Pyserini), signals, probe, gate, conformal, evaluation
src/baselines FLARE, DRAGIN, Adaptive-RAG classifier, LLM-independent features, single-estimator and global-conformal gates
scripts/      data download/build, translation, BM25 index, GPU job queue
runs/queue.yaml   every model run used in the paper (job id, model, language, pass, split, timings)
analysis/     make_all.py regenerates every table and figure; DECISIONS.md records analysis decisions
tests/        unit and pipeline tests (synthetic data; no model needed)
```

## Setup

Apple-silicon Mac (models run through MLX), Python 3.11, JDK 21 for Pyserini.

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.lock.txt      # exact versions used; requirements.txt = unpinned
brew install openjdk@21 && export JAVA_HOME=/opt/homebrew/opt/openjdk@21
huggingface-cli login                               # Llama-3.1-8B-Instruct is gated
.venv/bin/python -m pytest tests -q                 # no model or data needed
```

## Reproducing the tables and figures from released outputs (no GPU)

Download the release archive (data/processed + all model generations with token log-probabilities and hidden
states; see Data below) and unpack it at the repository root, then:

```bash
.venv/bin/python -m analysis.make_all --results results --out analysis --referee3-refit
```

Without `--referee3-refit`, `make_all` takes about 30 min on CPU (including the strict-match pass) but does not
rebuild `tables/lag_vs_maxent_seeds.csv`: the 50 fold seeds and the first 200 refit-bootstrap replicates behind the refit
row of Table 5 and Table S-lagseeds. The flag adds about 50 min per model (three models). The 14B size-trend
tables are rebuilt only when `results/qwen2.5-14b/` is present; otherwise `make_all` prints a warning.

Analyses added in revision (each reads saved outputs only; run after `make_all`):

```bash
.venv/bin/python -m analysis.matched_gates --n-boot 1000        # matched cross-fitted gates, TOST (Table S-matched)
.venv/bin/python -m analysis.cost_pareto                        # per-question cost, p50/p95 latency, Pareto fronts
.venv/bin/python -m analysis.label_sweep_cal                    # label sweep, calibration-only pool (Figure 2)
.venv/bin/python -m analysis.budget_figure                      # Figure 3 with bootstrap bands
.venv/bin/python -m analysis.split_checks                       # fold/split overlap assertions, split manifest
.venv/bin/python -m analysis.bm25_miracl_dev                    # BM25 indexes on MIRACL dev qrels (needs indexes)
.venv/bin/python -m analysis.helps_counts                       # n and helps counts used in captions
.venv/bin/python -m analysis.refit_more --reps 1000 --no-summary && .venv/bin/python -m analysis.refit_more --summary-only
.venv/bin/python -m analysis.refit_extend --reps 1000 && .venv/bin/python -m analysis.referee3 --parts Bsum
.venv/bin/python -m analysis.refit_mc                           # Monte Carlo error of the refit intervals
.venv/bin/python paper/tables/build_tables.py && bash paper/build_pdf.sh
```

The refit bootstrap (1,000 replicates per model) takes several hours on CPU and is resumable.

`analysis/manifest.json` records the configuration of each run. Seeds are fixed (13); the bootstrap uses
1,000 resamples and the guarantee check 1,000 calibration/test re-splits.

## Reproducing everything from scratch

```bash
.venv/bin/python -m scripts.download_data               # ungated raw sources -> data/raw/
.venv/bin/python -m scripts.check_coverage              # results/coverage.csv
.venv/bin/python -m scripts.build_data --langs en hi te bn
# English translations of Indic questions and native answers (NLLB-200 1.3B), GPU:
.venv/bin/python -m scripts.translate --lang hi         # repeat for te, bn
HF_HUB_OFFLINE=1 .venv/bin/python -m scripts.translate_answers --langs hi te bn
.venv/bin/python -m scripts.gold_flags && .venv/bin/python -m scripts.build_data --langs en hi te bn
.venv/bin/python -m scripts.build_bm25_index --langs en hi te bn   # MIRACL v1.0 corpora, ~1-2 h
.venv/bin/python -m scripts.cache_bm25 --langs en hi te bn
```

Model runs (closed-book, translated, RAG, 5-sample consistency, FLARE, DRAGIN) go through the job queue, which
holds a lock so only one model is loaded at a time and resumes by question id:

```bash
.venv/bin/python -m scripts.queue_run --dry-run          # list jobs in order
.venv/bin/python -m scripts.queue_run --only night1-     # e.g. run one group of jobs
```

`runs/queue.yaml` lists every job used for the paper with its status and timing. To rerun a job, copy its
entry with a new id and without the `status/started/finished/n_done/sec_per_q` fields; `sec_per_q` in each
finished entry gives the measured speed on an M5 Pro (64 GB).

Retrieval robustness checks (same queue): `rag_dense` (BM25 top-100 reranked by BGE-M3, top-5; `src/rerank.py`) and
`rag_xret` / `rag_xret_native` (English MIRACL index queried with the English question), job ids `dense-*`,
`xret-*`, `xretnat-*` in `runs/queue.yaml`.

Outputs: `results/{model}/{lang}/{closed_book,translated,rag,consistency,baseline_flare,baseline_dragin,rag_dense,rag_xret,rag_xret_native}.jsonl`,
`hidden.npy` (row order = closed_book.jsonl) and `config.yaml`. Row schema: `src/INTERFACES.md`.

## Data

`data/processed/{lang}.jsonl`: `id, question, question_en, answers, lang, subset (native|parallel), split`.
Native questions: NQ-open (en), IndicQA (hi), XOR-TyDi QA (te, bn). Parallel questions: IndicGenBench XorQA-In,
the same items in every language. Splits are 60/20/20 train/calibration/test per subset, seed 13.
Gold-answer flags for the parallel items (`gold_flags_parallel.csv`) are model-assisted judgments; the main
analysis keeps the rows flagged `ok` (`--gold-filter all` keeps every row).

The derived data inherit the licences of their sources; check them before redistribution.

## Notes

- Correctness is script-robust In-Accuracy (gold answer contained in the output after normalisation and
  transliteration); `--strict-match --no-en-aliases` gives the strict variant reported in the paper.
- Human check of the answer matcher: `analysis/judge_check.csv` holds 400 sampled Qwen2.5-7B answers with blind
  human labels (`human_correct`); `python -m analysis.make_judge_tool` rebuilds the labelling page and `--merge`
  merges a label file. Agreement is in `analysis/tables/judge_agreement.csv`.
- Robustness analyses (re-split and shift checks of the guarantee, Holm/TOST, decomposition, retriever
  robustness) run inside `make_all`; `python -m analysis.review2` and `python -m analysis.referee` run them alone.
- Generative AI was used to write code, run analyses and draft text; see the paper's
  Generative AI statement.

## Citation

To be added after publication.
