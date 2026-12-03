# Baselines: implementation notes and deviations from the originals

Owner: baselines-engineer. Sources checked on 2026-12-01: github.com/oneal2000/DRAGIN (src/generate.py,
config/*), github.com/jzbjyb/FLARE (src/openai_api.py, src/templates.py, configs/2wikihop_flare_config.json),
BalanceRAG abstract (arXiv 2605.20084).

## Module map
| Module | Kind | Entry point |
|---|---|---|
| `flare.py` | generation-time (queue `baseline:flare`) | `run(item, model, tok, retriever) -> dict` |
| `dragin.py` | generation-time (queue `baseline:dragin`) | `run(item, model, tok, retriever) -> dict` |
| `_lm.py` | step-wise MLX helper (continuation from a partial answer, last-layer attention) | `MLXLM(model, tok)` |
| `_text.py` | sentence split, token spans, word merging, function-word lists | — |
| `single_estimator.py` | offline gate | `tune_threshold`, `english_tuned_threshold`, `threshold_at_budget`, `decide` |
| `global_conformal.py` | offline gate (BalanceRAG-style, one threshold for all languages) | `global_threshold(scores, helps, alpha, method="crc"/"ltt")`, `decide`, `per_language_risk` |
| `llm_independent.py` | offline gate | `features(item, hits)`, `fit(X, y)`, `predict_proba(m, X)` |
| `adaptive_rag.py` | offline gate | `silver_labels`, `embed`, `fit`, `predict_proba`, `predict_label` |

Generation-time row fields (on top of the queue's id/lang/model/pass/question/answers): `answer,
n_retrieval_calls, n_lm_calls, latency_s, retrieval_queries, retrieved_docids, triggers, baseline_config`;
DRAGIN also `n_attention_passes` (extra forward passes for attention, not counted as LM calls,
matching DRAGIN's own counter).

## Shared adaptations (FLARE and DRAGIN)
1. **Model/runtime**: HF transformers → mlx-lm, 4-bit Qwen2.5-7B / Llama-3.1-8B instead of
   text-davinci-003 (FLARE) / Llama-2-chat, Vicuna (DRAGIN). Greedy decoding, as in both originals.
2. **Prompt**: the project's shared `src.generate.build_prompt` (zero-shot, short answer, same language as
   the question) instead of the originals' few-shot CoT exemplars (FLARE 2Wiki: CoT exemplars; DRAGIN: 6-shot
   CoT). Required so all methods share one template across languages. Consequence: answers are usually a
   single short sentence, so FLARE/DRAGIN mostly reduce to "generate, maybe retrieve once, regenerate";
   the multi-sentence machinery rarely fires. State this in the paper.
3. **Continuation**: partial answers are continued by appending the generated text after the chat
   template's assistant header (`apply_chat_template(..., tokenize=False) + prefix`, tokenized without extra
   special tokens). Passages go into the same `build_prompt(question, passages)` user turn.
4. **Stop rule**: same as all other passes — EOS or first complete non-empty line (`newline_stop`), plus the
   originals' 64-token budget (`generate_max_length=64`).
5. **Retriever**: the project's fixed BM25 (Pyserini MIRACL index per language) instead of Elasticsearch
   BM25 over the DPR Wikipedia dump; **k=5 passages** (project-wide top-5, same as Always-RAG) instead of
   FLARE topk=2 / DRAGIN retrieve_topk=3. Queries are left-truncated to the last 64 tokens of the LM's
   tokenizer (both originals' max_query_length=64 with left truncation).
6. **Queries are in the question's language** (native-language retrieval), as for the RAG pass.
7. **Sentence splitting**: regex on `. ! ?`, Devanagari/Bengali danda `। ॥`, and newlines, instead of spaCy
   `en_core_web_sm` (DRAGIN) / nltk punkt (FLARE), which do not handle hi/te/ta/bn consistently.
8. **Token → character alignment** uses incremental decoding; byte-level BPE tokens that split a multi-byte
   Indic character get an empty span and the completing token carries the character.

## FLARE (flare.py) — FLARE-direct, official config `configs/2wikihop_flare_config.json`
Kept: look-ahead of the next sentence (`look_ahead_truncate_at_boundary="sentence"`, min_sent_len=5);
trigger iff any token prob ≤ θ=0.8 (`look_ahead_filter_prob`); masked query, tokens with prob ≤ β=0.4
blanked (`look_ahead_mask_prob`, `mask_method="simple"`); regenerate the sentence with the new passages;
passages persist for later steps until replaced (`ctx_increase="replace"`, `reinit_ctx=false`).
Deviations:
- **No forced pre-retrieval** (`pre_retrieval=False`). The official config sets
  `look_ahead_pre_retrieval="first"`, i.e. it always retrieves with the question before the first
  look-ahead, so it never answers closed-book and can never retrieve less than Always-RAG. For a
  "whether to retrieve" comparison we follow the adaptive-retrieval reproductions (DRAGIN repo's FLARE,
  Moskvoretskii et al. 2025), which start without retrieval. `run(..., pre_retrieval=True)` reproduces the
  official behaviour if needed.
- **Query = question + masked look-ahead** (official option `only_use_look_ahead=false`) instead of the
  masked look-ahead alone (`only_use_look_ahead=true` in the 2Wiki config). With short answers the
  low-confidence token is usually the answer itself, so the masked sentence alone is often empty.
- θ/β are the FLARE repo's values, not the DRAGIN repo's FLARE re-implementation (`method="token"`,
  mean(1−p) over the sentence > 0.1 for Llama2-7b-chat/2Wiki).
- When the look-ahead is confident it is kept as the step output instead of being regenerated with the
  same context (identical under greedy decoding; saves one LM call).

## DRAGIN (dragin.py) — `AttnWeightRAG`, method="dragin", config Llama2-7b-chat/2WikiMultihopQA/DRAGIN.json
Kept: hallucination_threshold=1.0, query_formulation="real_words", retrieve_keep_top_k=25,
check_real_words=true, generate_max_length=64; RIND = (last-layer attention, solver "max": max over
later query positions, mean over heads, summed over a word's tokens; normalised within the sentence) ×
(mean full-distribution entropy of the word's tokens) × (#words in sentence); attention computed on the
generated tokens alone, without the prompt, as in the original; QFS = head-averaged last-layer attention of
the hallucinated words over all preceding words of question+text, top-25 content words in original order;
after retrieval keep only the first regenerated sentence; stop on >64 tokens, no growth, or "the answer is".
Deviations:
- **Threshold choice**: DRAGIN tunes the threshold per model × dataset (0.6–1.5). There is no config for
  Qwen2.5/Llama-3.1 or for single-hop QA; we use the Llama2-7b-chat/2Wiki config (7B chat model, the
  dataset shared by the FLARE and DRAGIN papers) unchanged, without retuning (no tuning on our data).
- **Attention extraction**: mlx uses fused SDPA, so last-layer weights are recomputed from the layer's
  q_proj/k_proj/RoPE on the layer input captured by a temporary hook (`_lm.attention_weights`; checked
  against mlx-lm's attention output in tests/baselines/test_mlx_attention.py).
- **Word merging** by whitespace in the decoded text instead of the SentencePiece "▁" marker (Qwen/Llama-3
  use byte-level BPE).
- **Content words**: DRAGIN keeps spaCy POS ∈ {NOUN, ADJ, VERB, PROPN, NUM}. spaCy has no POS models for
  hi/te/ta/bn, so all languages use the same rule: a word is "real" unless it is punctuation-only or in a
  small function-word list (`_text.STOPWORDS`; English list always applied too). This keeps more words than
  POS filtering (e.g. adverbs, auxiliaries missing from the lists).
- Sentence ↔ word assignment by character offsets instead of DRAGIN's substring search over joined tokens.
- Edge cases the original crashes on or leaves undefined: if every RIND hit is a function word
  (check_real_words would leave zero hits → division by zero in keep_real_words) we keep the unfiltered
  hits; if the QFS query is empty we fall back to question + text so far.
- **Early stop**: when a generation without a trigger ended by EOS/newline we stop instead of issuing one
  more LM call that would produce nothing (the original loops until no growth). After a retrieval the
  original's extra continuation call is kept unless the regenerated output was exactly one finished sentence.

## Adaptive-RAG classifier (adaptive_rag.py)
Original: T5-large fine-tuned on silver labels A/B/C (no retrieval / single-step / multi-step).
Ours: **two classes** (we have no multi-step strategy): A if closed-book correct, else B (both-wrong
questions → B, the original's single-hop inductive-bias rule). **Frozen multilingual encoder +
logistic-regression head** (default `intfloat/multilingual-e5-small`, CPU, "query: " prefix) instead of full
fine-tuning, trained on the pooled train split of all languages. Correctness metric for labels is the
analyst's choice (In-Accuracy recommended, as used for LAG labels). `embed` loads the encoder — the
analyst/experiment-runner calls it, not baselines-engineer; embeddings cache to .npy.

## LLM-independent features (llm_independent.py)
Original (arXiv 2505.04253) uses entity popularity (Wikipedia page views), entity graph/frequency
features, question type and complexity. Ours (project scope): language one-hot; question type from the
English version of the question (`src.signals.question_type`, identical definition across languages);
**entity coverage proxied by the fixed BM25 retriever** in that language's Wikipedia (fraction of question
content words found in top-k passages / their titles, top-1 BM25 score, top-1 minus top-k score gap);
question length; has-digit. No page-view popularity or entity linking (not available for hi/te/ta/bn at
our time budget). Classifier: DictVectorizer → median imputation → standardisation → logistic regression.
Target label is passed by the analyst (helps, or closed-book-wrong).

## Single-estimator gates (single_estimator.py)
Retrieve iff score > τ, scores oriented higher = retrieve (src.signals convention). τ tuned to maximise
policy accuracy on a tuning split (Moskvoretskii et al.: thresholds tuned on validation for In-Accuracy),
ties → fewer retrievals; `english_tuned_threshold` tunes on English rows only (RQ2 transfer);
`threshold_at_budget` for budget curves.

## BalanceRAG-style global threshold (global_conformal.py)
BalanceRAG certifies a pair of thresholds (LLM branch, RAG branch) with abstention, controlling error among
accepted answers via sequential graphical testing. Our setting has a single retrieve/no-retrieve gate and
no abstention, so we keep its essential property for our comparison — **one language-blind risk-controlled
threshold calibrated on pooled calibration data** — with the same score, decision rule and risk as LAG's
per-language thresholds (risk "fnr" = missed-helps rate; "miss" also available):
- `method="crc"`: conformal risk control via `src.conformal.crc_threshold` on pooled rows (marginal
  guarantee); the only difference from LAG's Mondrian thresholds is the conditioning.
- `method="ltt"`: high-probability version (P(risk ≤ α) ≥ 1−δ, δ=0.1 default), binomial-tail p-values with
  fixed-sequence testing — closer to BalanceRAG's certified thresholds. Not their two-threshold lattice.
`per_language_risk` reports the realised risk per language under the global threshold.

## Smoke-run observations (qwen2.5-7b, hi, n=5; results/smoke/qwen2.5-7b/hi/)
- **FLARE retrieved on 5/5 (2 LM calls each).** Expected from the faithful rule, not a bug: FLARE retrieves
  if ANY look-ahead token has p <= 0.8, and a Hindi answer spans several byte-level BPE tokens (often
  mid-character pieces), so at least one token below 0.8 is almost certain. With short answers FLARE then
  behaves like Always-RAG plus one extra generation. Check the trigger rate per language on the 200-q runs
  (English is expected to be lower); report it as a finding (θ=0.8 does not transfer to Indic tokenisation).
- **FLARE masked queries are fragmentary in Hindi** (e.g. "ब ीसि ी"): "simple" masking works per token, so
  blanking low-probability pieces of a word leaves loose vowel signs and consonant pieces. Kept faithful. The query still starts with
  the full question, so BM25 retrieval is driven by the question.
- **Fixed:** left truncation of a query to 64 tokens could cut inside a multi-byte character and leave a
  leading U+FFFD (hi-nat-0439). `truncate_query` now drops it (regression test added). Affects FLARE and DRAGIN.
- **DRAGIN answer "None" (hi-par-0422) is the model's own output, not a code bug.** The row has
  triggers=[true], 1 retrieval, 2 LM calls: the loop stopped at the "regeneration is one finished sentence"
  exit, which means the regenerated text was exactly "None". The code cannot turn a Python None into the string "None"
  (`join_text` drops falsy parts; `Gen.text` is always decoded text). The QFS query retrieved 5 irrelevant
  passages (US/Mexican state capitals, Maharashtra; none mention भुवनेश्वर), and DRAGIN discards the
  hallucinated closed-book sentence, so the model answered "None" from the passages. Passed through unchanged.
  Regression tests cover both the empty-regeneration path and the literal-"None" pass-through.
- Qwen sometimes answers Hindi questions in English ("Ganga", "Bhubaneswar") despite the prompt; this
  affects every pass equally (shared prompt), and it is for the evaluator/judge to handle.

## Tests
`tests/baselines/` (pytest, fakes only; the MLX attention test builds a tiny random 2-layer Qwen2 and is
skipped when mlx-lm is not installed — no checkpoint is ever loaded).

## Tuned-threshold FLARE / DRAGIN (PANEL_REVIEW.md persona 3, action item 20; added 2026-12-02 night)
**Why a GPU pass is needed (simulation from saved rows is not possible).** (1) The default-threshold runs
(`baseline_{flare,dragin}.jsonl`) cover the test split only; tuning needs cal rows. (2) The rows log only boolean
`triggers`, not the per-token probabilities (FLARE) or RIND values (DRAGIN) that drive the trigger. (3) For any
threshold that fires MORE often than the default, the retrieval-conditioned answer of the newly firing questions
was never generated (and for DRAGIN the QFS query, hence the passages, change with the threshold). The closed-book
pass's token logprobs could approximate FLARE's step-1 score for lower thresholds only, and its prompt tokenisation
differs from `_lm.MLXLM` (string chat template + continuation), so it is not exact either.

**One-pass exact sweep** (`threshold_sweep.py`, `flare_sweep.py`, `dragin_sweep.py`; queue passes
`baseline:flare_sweep` / `baseline:dragin_sweep`, `out_name: tune_flare` / `tune_dragin`, so files are
`results/{model}/{lang}/tune_{flare,dragin}.jsonl` and are NOT picked up as default-threshold baselines).
The unchanged `flare.run` / `dragin.run` is executed once per grid threshold through a memoising LM/retriever
wrapper (greedy decoding + BM25 are deterministic), so each grid threshold is evaluated exactly as a standalone
run, and the GPU pays only for distinct generations / attention passes / searches. Everything except the
threshold = published defaults (FLARE beta=0.4, k=5, no pre-retrieval; DRAGIN top-25 real words, k=5).
- FLARE grid θ ∈ {0, .01, .02, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .99, 1} (0 = never fires, 1 = always).
- DRAGIN grid ∈ {0, .25, .5, .75, 1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 1e9} (1e9 = never fires).
- Rows: `sweep` (per threshold: answer, n_retrieval_calls, n_lm_calls, n_attention_passes, triggers,
  retrieval_queries, retrieved_docids, attributed latency), `step1_score` (FLARE: min token prob of the first
  closed-book look-ahead sentence, step 1 fires iff ≤ θ; DRAGIN: max RIND value of the first closed-book
  generation, step 1 fires iff > threshold), `n_real_generate/attention/retrieval` (actual GPU work), top-level
  answer/counters = the default threshold (reproduction check against `baseline_*.jsonl`).
- Attributed latency per threshold = sum of measured times of the LM/attention/search calls that threshold's run
  used (cached or not); excludes Python overhead. Wall time of the whole sweep is the row's `latency_s`.
- Rows: gold-ok cal + test (313/lang, same selection as the size14b jobs); the test part is a superset of the ids
  in tables/online_baselines.csv, and evaluation is restricted to exactly those common ids.

**Threshold selection rule (fixed in advance, before any sweep result exists).** Maximise In-Accuracy
(script-robust, the project's label metric) on the tuning cal rows — pure accuracy, no budget term; ties →
lower retrieval rate (share of questions with ≥1 retrieval) → fewer mean LM calls → closer to the published
default. `en_tuned`: chosen on English cal rows, applied unchanged to every language. `lang_tuned`: chosen on
that language's cal rows (~150-160 gold-ok rows). Reported only on test ids.

**Evaluation** (`tune_thresholds.py`, called by analysis/make_all.py → tables/baseline_tuned.csv): per model ×
lang × method × tuning (default / en_tuned / lang_tuned): threshold, cal accuracy, test In-Acc, F1, retrieval
rate/calls, LM calls, attributed latency; paired exact McNemar + paired bootstrap vs always-RAG, vs the same method at
its default threshold, and vs LAG full_lang at α=0.2 (fixed cal/test split decisions — the tuned baselines are
themselves fixed-split, so cross-fit LAG decisions are not mixed in); `default_matches_baseline` = share of test
ids whose default-threshold sweep answer equals the Night-2 `baseline_*.jsonl` answer (should be ~1; MLX
nondeterminism across runs would show here). Tests: tests/baselines/test_threshold_sweep.py (sweep ≡ standalone
runs at every grid point, fewer real LM calls), test_tune_thresholds.py (selection + table on synthetic rows).
