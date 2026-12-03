# Analysis decisions (provisional; user confirms at the pilot checkpoint)

Each is a `python -m analysis.make_all` option, so changing it needs no code rewrite.

1. **Controlled risk** (`--risk fnr`, default): per language, the missed-gain rate among "helps" questions,
   P(p̂ ≤ τ | helps, lang) ≤ α. The loss is monotone in τ and bounded by 1, so conformal risk control
   (Angelopoulos et al., 2022) applies on each language's calibration rows (Mondrian). Alternative:
   `--risk miss` = P(helps and not retrieved). Reported, not controlled: accuracy loss vs Always-RAG
   (`acc_loss_vs_always` in tables/settings.csv), budget, over-/under-confidence, hurts retrieved.
   Implementation: src/conformal.py.
2. **Correctness for gain labels** (`--label-metric in_acc`, default): In-Accuracy via the shared
   `normalize_answer`. Options: `f1` (token-F1 ≥ 0.5), `em`. LLM-judge labels: later, once validated on
   analysis/judge_check.csv.
3. **Cross-lingual agreement for English** is undefined (question_en == question): `xling_disagree` is NaN for
   en rows, an `is_english` indicator is added, and English-only fits (en gate, en-trained ablations, the en
   per-language gate) exclude the xling family. Indic per-language gates and the pooled gate use it (pooled:
   median-imputed for en + `is_english` + language one-hot). Implementation: analysis/load.py, analysis/scoring.py.
4. **Hidden state**: layer floor(n_layers/2), last prompt token (as written by src/generate.py into hidden.npy,
   row order = closed_book.jsonl). Probe trained on English train rows only (src/probe.py).

Other fixed choices: splits from data/processed/{lang}.jsonl (hash fallback, counted in manifest.json);
signal orientation fixed a priori (higher = retrieve), never flipped per language; gates trained on `train`,
thresholds on `cal`, everything reported on `test`; RQ1 AUCs of untrained signals use all labelled rows,
trained gates exclude their training rows; label sweep pool = that language's train+cal (unused by the en gate),
en: cal only; 1,000-sample percentile bootstrap, exact McNemar.

5. **Script-robust correctness** (default on; `--strict-match` disables, `--no-en-aliases` drops aliases).
   Models often answer Indic questions in Latin script ("Agra" for gold "आगरा"). A prediction counts as correct
   if it matches under the strict normaliser OR under a loose phonetic key: Indic runs → ITRANS
   (indic-transliteration), then fold aspiration, voicing (g/k, d/t, b/p, j/c), w/v, z/j, non-initial vowels and
   gemination; keys shorter than 2 characters fall back to strict. Gold also includes the item's `answers_en`
   (data/processed, parallel subset). Robust matching only ever adds matches. Known looseness: different names
   with the same consonant skeleton (e.g. "Paris"/"Pirs") match. Strict vs robust In-Acc per language × pass is
   in tables/script_diagnostic.csv; `*_in_acc_strict` columns keep the contract-strict score. The cross-lingual
   agreement signal uses the same robust comparison, so an Indic-script and a Latin-script answer can agree.

6. **Gold-quality filter** (`--gold-filter ok`, default; `all` for robustness). data/processed rows carry
   `gold_flag` ∈ {ok, wrong, ambiguous, unreviewed} (owner: data-engineer). Main analyses keep rows with
   gold_flag = ok plus native rows that are `unreviewed`; parallel rows must be `ok`. Rows without the field
   are kept, with a warning. With the default filter, make_all also recomputes accuracy, gain classes, RQ1 AUC,
   transfer settings and budget AUC on all rows (tables/*__gold_all.csv; skip with `--no-gold-robustness`).
   Rows kept per language × subset × flag: tables/gold_counts.csv. Filtering happens before scoring, so gates,
   probe and thresholds are trained only on kept rows; hidden-state arrays are re-aligned.

7. **Translated-pass gold and cross-lingual agreement** (approved with Night 1 defaults).
   - The translated (English-question) pass is scored against `answers` + `answers_en` + `answers_en_mt`
     (data-engineer's MT of native gold into English). Rows that have MT gold (`tr_has_mt_gold`) and rows correct
     only through it (`tr_correct_via_mt_only`) are counted in tables/translated_pass.csv; the clean number is
     `acc_parallel_clean` (parallel subset, human `answers_en` only).
   - Cross-lingual agreement for Indic rows (corrected; no learned threshold): continuous
     `xling_sim` = 1 if the two answers match under script-robust string matching (either direction), else the
     cosine similarity (clipped to [0,1]) of `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
     embeddings (CPU, cached locally). The gate feature and the RQ4 single-signal score are
     `xling_disagree` = 1 − `xling_sim`. Where a binary agree/disagree is reported, it uses the a-priori cutoff
     `xling_sim` ≥ 0.8, labelled as such (manifest.json: models.*.xling). `--embed-model none` = string match only.
     English rows stay NaN (#3).

8. **Entity coverage and baseline id sets.** `entity_coverage` (+ `entity_coverage_title`, `bm25_top1`,
   `bm25_gap`) are computed by reusing `src.baselines.llm_independent.coverage_features` on cached BM25 hits
   (`--hits-dir`, default results/cache/bm25/{lang}.jsonl), and they belong to the question-side feature family.
   Without cached hits they are NaN, with a warning. FLARE, DRAGIN and the 5-sample consistency reference run on
   the 200-question test subset, so the baseline comparison (tables/online_baselines.csv) and
   tables/budget_auc_common_ids.csv evaluate EVERY method on the per-language intersection of test ids covered by
   all baseline files and the consistency pass.

9. **answers_en_mt is SOFT gold** (orchestrator, Day 2, after the data-engineer MT spot check: 30 native rows,
   13% wrong, 23% questionable; names rendered as words, hallucinated sentences, padding). It is used ONLY to score
   the translated (English-question) pass, as an extra alias next to the native gold (`answers`, script-robust)
   and human `answers_en`; it never enters closed-book/RAG scoring, gain labels, or `xling_disagree` (which compares
   the two model answers, no gold). Every translated-pass number is reported with its MT-free and clean variants
   (tables/translated_pass.csv): `acc_all_no_mt`, `acc_parallel_clean` (parallel rows: human question_en + human
   answers_en, no MT anywhere), `acc_native_unpadded` (native rows minus `tr_mt_padded` rows, i.e. an MT alias ≥3
   words longer than the native gold; hi 5, te 53, bn 61 of 500), `n_correct_only_via_mt`. RQ4 robustness:
   tables/rq4_robustness.csv gives single-signal AUC ("helps") per Indic language on all / parallel (human question
   translation) / native (MT question) / native_unpadded rows.
10. `--no-consistency` ignores consistency.jsonl (used for the Day-2 run while the consistency pass was still writing);
   the consistency-dependent tables are regenerated without the flag once all 200 rows/lang exist.
11. **Feature families split by cost** (analyst, Day 2, 07:30). The former "question-side" family is split into
   `bm25` (bm25_top1, bm25_gap, entity_coverage, entity_coverage_title — all computed from the top-5 BM25 hits, so they
   need a BM25 search for EVERY question; no LM call) and `question` (q_len, question type — question text only, free).
   "entity coverage" is a BM25 proxy (question content words found in the retrieved passages), so it belongs to `bm25`.
   Language is not a feature of per-language gates (constant); the pooled gate adds a language one-hot. Costs:
   src/gate.py `FAMILY_COST`; ablations drop each family and bm25+question together (tables/ablations.csv,
   `dropped_cost`). `search_calls` in tables/settings.csv counts BM25 searches including the gate's own feature
   search (1.0 for any gate using `bm25`); `retr_calls`/`budget` count RAG generations (long-prompt LM calls).
12. **Two-part gate (EXPLORATORY, analyst, Day 2).** Per language, trained on that language's train rows:
   p1 = LR(logit family + en-trained cb_wrong probe) for target closed-book wrong; p2 = LR(bm25 + question-only
   features) for target RAG right (`rag_in_acc`); variant `_top5`: p2 for target "gold answer string in the top-5
   BM25 passages" (`ans_in_top5`, strict normaliser, title + text of cached hits; a target only, never a feature).
   Score = p1·p2, then the same Mondrian CRC thresholds (settings `twopart_lang`, `twopart_lang_top5`) and budget
   curves. Not part of LAG; component AUCs and an independence check in tables/twopart_gate.csv.
13. **Online-baseline paired tests** (tables/baseline_tests.csv): on the common id set (#8), FLARE/DRAGIN vs always-RAG,
   vs max entropy at matched budget (retrieve for the top-k questions by max entropy, k = number of questions on which
   the baseline retrieved at least once; ties broken by the fixed-seed order used in the budget curves), and vs LAG
   full per-language at α=0.2. Paired bootstrap (1,000) on per-question correctness + exact McNemar. LM calls:
   baseline = logged `n_lm_calls`; max entropy = 1 + retrieve; LAG = 1 + xling call (Indic) + retrieve; always-RAG = 1.
14. **Size trend** (tables/size_trend.csv) is built from the other tables, so its numbers are identical to them:
   cb/RAG In-Acc on test (CI from accuracy.csv), helps/hurts rate on all labelled rows (gain_classes.csv), max-entropy
   AUC for helps vs closed-book wrong on all labelled rows (rq1_auc.csv), full_lang realized missed-gain rate,
   budget and accuracy at α=0.2 (settings.csv). label_sweep.csv no longer has `frac_reps_fnr_le_alpha` (resamples
   share one test set, so it is not a coverage probability); report mean ± sd only.
15. **Cross-lingual call cost** (orchestrator, Day 2, 09:00). LAG keeps the cross-lingual feature in the main tables
    (it is the method as specified), but its cost (2.61–2.85 LM calls/q in Indic vs 1.61–1.85 without) is reported
    next to every accuracy number, and the paper recommends dropping the call in practice: RQ4 shows it adds nothing,
    and the two-part gate matches LAG without it.
16. **Adaptive-RAG classifier baseline** (analyst, Day 2, 09:10). src/baselines/adaptive_rag.py as written by the
   baselines-engineer: frozen `intfloat/multilingual-e5-small` ("query: " prefix, CPU, not an LLM) + logistic regression
   on the pooled train split of all languages, silver label = closed-book wrong (A/B only, no multi-step strategy).
   Evaluated like the other gates on the 151 test ids per language: ROC-AUC (helps, cb_wrong), per-language CRC
   threshold on that language's cal rows at α=0.2 (missed-gain risk), budget AUC + paired bootstrap vs max entropy.
   tables/adaptive_rag.csv/.tex, written by `python -m analysis.adaptive_rag` (no full rerun) and by make_all, which now
   runs this baseline by default (`--no-adaptive-rag` to skip; tests skip it so they never load the encoder). Embeddings
   cached in analysis/cache/e5_{model}.npy. In a full make_all the score also enters rq1_auc/budget_auc/offline_baselines.
17. **Review robustness analyses** (analyst, Day 3, 09:40; REVIEW.md items 4, 5, 7, 12). All offline, no LLM; each runnable
   alone and wired into make_all.
   - Guarantee re-splits (`python -m analysis.guarantee`, tables/guarantee_resplit.csv, guarantee_counts.csv): gates/probe
     fixed (trained on train); 1,000 re-splits (seed 13) of each language's cal+test rows into parts of the original
     sizes (162/151), drawn independently per language, NOT stratified by label (plain exchangeable splits = the CRC
     assumption). Thresholds recalibrated exactly as settings_table (NaN score -> retrieve). CRC bounds the expected
     miss rate, so the check is mean realised miss <= α; the share of re-splits with miss <= α is reported but is not
     guaranteed to be high. guarantee_counts.csv also recounts the single-split cells for every setting in settings.csv.
   - RQ1 confound (`python -m analysis.rq1_confound`, rq1_diff.csv, rq1_by_subset.csv): English has 302 gold-ok parallel
     rows, so the parallel comparison is paired by item (resample parallel items jointly); all/native differences use
     independent bootstraps per language. Two-sided bootstrap p = 2 min(P(d<=0), P(d>=0)).
   - Strict matching: make_all reruns itself with `--strict-match --no-en-aliases` into {out}/strict (skip: `--no-strict`)
     and writes tables/strict_vs_robust.csv (`python -m analysis.strict` rebuilds it from the two table dirs).
     Strict = the paper's definition (gold in the question's language, exact normalised containment); it changes labels.
   - F1/EM and latency (`python -m analysis.cost_metrics`, f1_em.csv, latency.csv): same retrieve decisions as
     settings.csv at α=0.2. Latency = saved per-pass latency_s (generation) + retrieval_latency_s (BM25 from cache);
     NLLB question MT is offline and untimed. FLARE/DRAGIN files cover all 151 gold-ok test ids, so id_set rows equal test.
18. **Review round 2 analyses** (analyst, Day 3, ~12:20; REVIEW.md round 2 New 1, New 2, New 8, New 10, N2, N3).
    Offline, no LLM; `python -m analysis.review2` (standalone) and called from make_all (skipped in the strict pass,
    `--no-review2` to skip, `--n-boot-10k` sets the resamples).
   - rq1_diff_all.csv = rq1_diff.csv design (independent per language for all/native, paired by item for parallel)
     with 10,000 resamples (vectorised AUC; at 1,000 it reproduces rq1_diff.csv exactly). rq1_diff_summary.csv counts
     p<.05 drops/rises out of model x lang x signal cells; p-values are uncorrected for multiple comparisons.
   - guarantee_shift.csv: gates fixed (trained on train). Within each language, thresholds are calibrated on one
     question source and tested on the other. Two row sets: `cal->test` (source cal split -> target test split; few
     parallel positives, 0-13 per cell) and `nontrain` (all cal+test rows of each source, more positives; still unseen
     by the gates). en_only = English threshold from English source rows; pooled+global = one threshold from all
     languages' source rows. p_exceed_binom = one-sided binomial P(misses >= observed | n positives, rate alpha).
   - adaptive_rag_tests.csv: Adaptive-RAG decisions = per-language CRC threshold on cal at alpha=.2 (as adaptive_rag.csv)
     on the full test split (151/lang), compared like baseline_tests.csv (always-RAG, max entropy top-k at the same
     number retrieved, LAG full_lang) plus max entropy with its own per-language threshold.
   - pvalues_10k.csv: every bootstrap test of paired_tests, paired_auc_tests, baseline_tests, adaptive_rag_tests, the
     Adaptive-RAG budget-AUC difference and rq1_diff rerun with the same code and seed at 1,000 and 10,000 resamples.
   - Near-duplicates (dedup_sensitivity.csv): ids were not recorded when FINDINGS noted "6 pairs (te 4, bn 2)". Re-found
     by scanning native rows of different splits (difflib ratio >= .80 on the normalised Indic question with a shared
     normalised gold answer, or ratio >= .95) and reading the English questions. Core = 6 identical questions (te
     0045/0078, 0146/0409, 0154/0343, 0162/0486; bn 0161/0169, 0305/0344), matching the recorded count. Extended adds
     4 same-fact rephrasings (hi 0070/0178, te 0108/0304, bn 0071/0396, bn 0091/0476). The non-train member is
     dropped; all dropped rows are cal/test, so gates are unchanged and dropping after scoring equals a rerun.
   - accuracy_by_subset.csv: In-Acc by lang x subset x split for cb/rag/translated pass. On parallel items the
     translated pass uses the human English question, so it equals the English run's closed-book answer.
19. **Referee-report analyses** (analyst, Day 3, ~13:10-14:50; REFEREE_REPORT.md Majors 1-6, Minors 1/4/5). Offline,
    no LLM; `python -m analysis.referee` (standalone) and called from make_all after review2 (skipped in the strict
    pass, `--no-referee` to skip; `--n-boot-10k`, `--resplits` apply). Gates/probe fixed as trained on train.
   - rq1_decomposition.csv: the negatives of "helps" are correct closed-book answers (wasted+hurts) and useless rows,
     so exactly AUC_all = w AUC(helps vs correct) + (1-w) AUC(helps vs useless), w = n_correct/(n_correct+n_useless)
     (identity checked in tests). "Within-error AUC" = helps vs useless = AUC among closed-book-wrong rows. Per model x
     lang x signal (max/mean entropy, perplexity, probe) x subset (all/native/parallel), rows of each language
     resampled independently (10,000; same row draw for all three AUCs and w). Composition: auc_std_at_en_mix = the
     language's two component AUCs mixed with English's w; diff_all = diff_std (component change at English mix) +
     composition_part; composition_share_of_gap = composition_part / diff_all (unstable when diff_all is near 0).
     Holm within model group (7B+8B | 1.5B) x subset, over signals x languages (24 cells for 7B+8B).
   - Holm (holm_summary.csv): p_holm columns added to the CSVs (not .tex) of rq1_diff_all (family = target x subset),
     paired_tests (alpha x comparison), paired_auc_tests (comparison), baseline_tests (baseline x comparator),
     adaptive_rag_tests (comparator); every family is split by model group (7B+8B vs 1.5B), so families span
     languages (and the two main models), not tables. The paper did not pre-register primary tests; these families
     are a post-hoc choice that matches how the text groups claims.
   - equivalence.csv: bootstrap TOST (1,000 paired resamples of the 151 test rows): p_tost = max(P*(d <= -m),
     P*(d >= m)); equivalent at 5% iff the 90% percentile CI lies inside (-m, m); margins .02 and .01; mdd_80power =
     2.8 x bootstrap SD (two-sided 5%, 80% power, normal approximation). Quantities: budget-curve AUC (LAG vs max
     entropy, English gate vs max entropy, LAG vs LAG without the cross-lingual family) and accuracy of LAG full_lang at
     alpha=.2 vs max entropy retrieving for the same number of test questions.
   - rq2_resplit_diff.csv / policy_ranking.csv: the same 1,000 re-splits as guarantee_resplit.csv (same seed, same
     RNG calls; equality of means checked in tests), now keeping per-split values so paired differences have a mean
     and SD. Ranking adds mean/perplexity thresholds and always/never on the same test parts. Compliant = mean
     re-split miss <= alpha. Latency and LM calls are from latency.csv (original test split, alpha=.2; no latency
     for mean-entropy/perplexity settings), latency ratio = setting / always-RAG in the same cell.
   - guarantee_shift_matched.csv: part shift_matched_budget = guarantee_shift.csv's design (both row sets, both
     directions) for LAG full_lang and per-language max entropy, plus each score retrieving top-k on the target rows
     at the other's budget (k = number the other retrieves), with hurts_retrieved = P(retrieve and hurts) and accuracy
     loss vs always-RAG. Part mondrian_lang_x_source: 1,000 re-splits of each language's cal+test rows (as
     guarantee.py); threshold from the calibration part per language (current) or per language x source; evaluated
     on the test part's parallel and native rows separately; plus the original split.
   - answer_length.csv: gold length = fewest normalised whitespace tokens among the question-language gold answers
     (bins 1, 2, >=3). Sensitivity drops >=3-token items from every split (gates not refit; thresholds refit on the
     remaining cal rows) and recomputes max-entropy gain AUC (+ Indic-English diff, 10k) and full_lang / per-language
     max entropy at alpha=.2.
   - probe_targets.csv: probe_en (trained on helps, reported in RQ1) and probe_en_cbw (trained on closed-book wrong,
     computed by scoring.add_probe but not reported before), AUC for both targets on all labelled rows (English train
     rows out-of-fold), 1,000-resample CIs.
   - retriever_robustness.csv: per model, for each alternative RAG pass in results/{model}/{lang}/: rag_dense (BM25
     top-100 reranked by bge-m3, top-5; all gold-ok cal+test rows, 313/lang), rag_xret (English MIRACL index, query =
     human question_en; parallel gold-ok cal+test, 113/lang) and rag_xret_native (English index, query = MT
     question_en; native cal+test, 200/lang). A pass is analysed only if it covers every row it should, else a
     "skipped: incomplete" row (Qwen-1.5B has none). English-index retrieval with the English question is the BM25
     pass itself, so English uses rag.jsonl for rag_xret/rag_xret_native (English rows identical in both retriever
     columns). Gain labels re-derived with src.evaluate.score_row (same matcher); max-entropy gain AUC + Indic-English
     difference (10k independent bootstrap); full_lang: gate fixed (trained on BM25 labels), threshold refit on cal
     with the new labels, alpha=.2, evaluated on test (8-56 test positives per cell; very small for xret).
     retriever_robustness__gold_all.csv: rag_xret on all 200 parallel cal+test rows (gold_filter=all frame, gates refit
     on its train rows, as the *__gold_all tables). `python -m analysis.referee --only-retriever-judge` rebuilds these
     and judge_label_flips.csv without the other tables.
   - judge_label_flips.csv: on the labelled judge rows of the primary model (394/400; each row = one pass of one
     question), the human label replaces that pass's automatic In-Accuracy, the other pass stays automatic, and the
     gain label is recounted. Unweighted: the robust_only stratum is oversampled, so counts are not population rates.
   - Qwen2.5-1.5B Telugu cross-lingual AUC .283 (REFEREE Minor 4), traced from the rows: 237/802 Telugu rows have a
     purely numeric answer in both passes (closed-book and English-question). MiniLM cosine between two different
     digit strings is high (mean similarity .67 vs .38 for other rows), so "disagreement" is low even when both
     numbers are wrong. Those rows are where retrieval helps most (helps .16 vs .053): retrieval supplies the exact
     number, e.g. 35 XOR-TyDi "zip code of X village" questions with helps .71. 56% of the 1.5B Telugu helps rows are
     both-numeric, vs 44% (Qwen-7B) and 28% (Llama). Dropping both-numeric rows moves the AUC from .283 to .382; it
     stays below .5 because the 1.5B Telugu closed-book answers are often degenerate (repeated syllables, years for
     who/where questions), which makes the cross-lingual similarity low on useless rows. So the inversion is a
     property of the embedding similarity on numbers plus the native question mix, not a scoring or alignment bug;
     only partly explained by the numeric rows.
   - Dedup sensitivity, extended 10-pair variant (REFEREE Minor 5; numbers already in dedup_sensitivity.csv, no new
     code): max |change| over all settings/signals, 7B+8B: RQ1 AUC .010, alpha=.2 miss .050 (Qwen bn pooled+Mondrian
     .250 -> .200), budget .055 (same cell), accuracy .007; with the 1.5B model the miss change reaches .111 (1.5B bn
     per-language perplexity threshold .185 -> .296, 27 test positives). Core 6-pair variant: AUC .011, miss .025.

20. **Referee round 2: observable-proxy Mondrian groups and one p-value per contrast** (analyst, Day 3, ~17:00;
    REFEREE_REPORT.md round 2 New 2 and Minor 1). Offline, CPU only.
   - analysis/guarantee_proxy.py (standalone `python -m analysis.guarantee_proxy`; called by make_all inside the referee
     block). Mondrian groups = language x tercile of an observable proxy, edges fit per language on train rows only:
     bm25_top1 (BM25 top-passage score; the gate already runs this search) and entity_coverage. Control random3 =
     crc32(id) mod 3 (same group sizes, no information), and, for the shift test, the same score cut once per language
     at the proxy rule's budget (top-k). Language-only and language x source rows reproduce guarantee_shift_matched.csv
     exactly (same draws; tested). Tables guarantee_proxy.csv (+ compact .tex), guarantee_proxy_summary.csv/.tex.
   - Reading: the proxy groups raise the budget (lower thresholds from smaller groups), and that is what restores
     compliance; at the same budget a single per-language cut misses as few or fewer helps rows. Not a constructive fix.
   - rq1_decomposition.csv p_all / p_all_holm are now copied from rq1_diff_all.csv p_boot / p_boot_holm (target helps):
     same rows and point estimate, but the decomposition used other bootstrap draws (seed per language, parallel not
     paired by item), so Holm values differed (e.g. Qwen hi max entropy .018 vs .027). Old values kept as
     p_all_decomp_draws. referee.canonical_p_all, run at the end of referee.write_tables. rq1_diff.csv (1,000
     resamples, unadjusted) remains the round-1 table; pvalues_10k.csv p_10k already equals rq1_diff_all p_boot.

21. **Panel review CPU analyses, items 11-18 and 22** (analyst, Day 3, ~17:25-18:10; PANEL_REVIEW.md merged action
    list). New module analysis/panel.py (standalone `python -m analysis.panel [--items 11 12 ...]`; called by make_all
    after the referee block, skipped in the strict pass, `--no-panel`). Offline, CPU only; no model weights loaded
    (item 15 loads tokenizers only). All analyses are post hoc (exploratory). Tests: tests/analysis/test_an_panel.py.
   - Item 11, cross-fitting. K=5 folds over question keys (a parallel item `xx-par-NNNN` has one key in all languages,
     so it is never in training in one language and held out in another), stratified by subset, seed 13. Fold k:
     test = fold k, calibration = fold k+1 mod 5, train = remaining three folds, i.e. the 60/20/20 proportions of the
     fixed split. Probe, gates (scoring.score_all) and every threshold (experiments.settings_table) are refit per fold
     with unchanged code; each of the 802 labelled questions per language is held out exactly once. Aggregation:
     AUCs pooled over held-out rows (per-fold mean/sd also given); settings = concatenated held-out decisions;
     budget-curve AUC = fold-size-weighted mean of per-fold AUCs (each fold ranked by its own gate). CIs: 1,000
     bootstrap resamples of questions with fold models and thresholds fixed (so they omit gate-refit and
     calibration-draw variability; they are conditional CIs); Indic - English contrasts resample question keys
     (cluster bootstrap). fixed_* columns recompute the statistic on the original split for spot-checks. Untrained
     signals (entropy, perplexity) have the same AUC as before (already all 802 rows); only CIs/contrasts change.
   - Item 12. Nested re-split: 1,000 bootstraps of each language's 313-question cal+test pool x 50 random re-splits;
     to avoid a resampled question sitting in both parts, the cal/test partition is drawn over the original
     questions and each copy follows its question. Verdict meets/fails only if the 95% CI of the mean miss excludes
     alpha. Shift: Clopper-Pearson per cell (guarantee_shift rows unchanged), and pooled Indic miss (sum missed / sum
     positives over hi, te, bn) with a cluster bootstrap (questions resampled within language and part, thresholds
     refit, same draw for both models in 7B+8B).
   - Item 13. Flip rates from the 394 human labels (Qwen-7B only) per pass, pooled over languages, weighted by the
     judge sample weights: closed-book FN .050 (8/161), FP .071; RAG FN .183 (20/113), FP .014. Three views: class-
     conditional noise (analytic: AUC_obs - .5 = (AUC_true - .5)(1 - e_n - e_p), verified by simulation in the
     test), score-independent random relabelling (simulation, 1,000 draws), adversarial worst case. Llama uses the
     Qwen rates (unverified; flagged in the table).
   - Item 14. Per-language Learn-then-Test: binomial p-value for H0 miss(tau) > alpha at each positive-score
     candidate, fixed-sequence from the most-retrieving threshold, delta = .1 (vectorised copy of
     src/baselines/global_conformal.ltt_threshold, equality tested). Fixed split + 1,000 re-splits.
   - Item 15. Token counts are the logged n_prompt_tokens / generated token ids of each pass; re-tokenising 10
     closed-book prompts per language with transformers.AutoTokenizer (local mlx-community tokenizer files, no
     weights) reproduces the logged counts 120/120 (tables/tokenizer_check.csv). BM25 search time was not logged
     (hits came from results/cache/bm25), so scripts/time_bm25.py timed 100 seeded real searches per language
     (+ document fetch, 5 warm-up queries, single thread, warm OS cache) on data/indexes ->
     results/bm25_search_timing.csv; the per-language mean is added once per question for every policy that
     searches (BM25-feature gates always, others when they retrieve). Break-even: utility = acc - lambda * cost with
     cost = passage-injection rate or relative prompt tokens, lambda 0..0.5; break_even_lambda = (acc_always -
     acc_policy) / (cost_always - cost_policy), bootstrap CI over questions; alpha = .2 only.
   - Item 16: recall after truncation uses the same normaliser and containment as scripts/cache_bm25.report, with
     each hit's text cut to PASSAGE_MAX_CHARS (1,000) as in src/generate.build_prompt. Robust-match dependence =
     share of In-Accuracy-correct answers not correct under strict matching (in_acc_strict).
   - Item 17: rag_dense (BGE-M3 rerank of 100 BM25 candidates) relabels gain on the 313 cal+test rows; gates fixed;
     same 1,000 re-splits and ranking rule as policy_ranking.csv.
   - Item 18: composition share recomputed per bootstrap draw, median over all 24 7B+8B Indic cells (no selection);
     model-pooled contrast = mean over 2 models x 4 signals of (AUC_lang - AUC_en); cluster bootstrap over keys,
     same draws for both models.
   - Item 22: weighted CRC (Tibshirani et al. 2019) with the density ratio p_par/p_nat from a logistic classifier
     native-vs-parallel on BM25 + question-only features, fit on that language's train rows; calibrate on native
     non-train rows, test on parallel non-train rows. One threshold per language: the test-point weight in the CRC
     bound is the mean test weight (approximation to per-query thresholds). Float tolerance 1e-12 at the boundary
     so equal weights reproduce crc_threshold exactly (tested).

22. **Qwen2.5-14B size trend on matched rows** (analyst, Day 3, ~23:58; analysis/size14b.py). Qwen2.5-14B was run
   only on the 313 gold-ok cal+test rows per language (162 cal, 151 test), so it is kept out of the full pipeline:
   `analysis.load.PARTIAL_MODELS` excludes it from `discover()` (every standalone CLI and make_all's main loop);
   `build_frame` still loads it. size14b compares 1.5B, 7B, 8B and 14B on the ids all four share (= 313 per
   language, all from 14B's run; asserted by warning otherwise). Only training-free quantities: In-Acc (robust,
   1,000-sample bootstrap CI), gain-class rates, max-entropy and perplexity ROC-AUC for closed-book error, gain
   (helps) and within-error (helps vs useless, closed-book-wrong rows only), Indic - English AUC difference (10,000
   resamples, independent per language as rq1_diff_all 'all'), per-language CRC on max entropy (risk = fnr, the
   pipeline default; cal -> test, alpha = .2) vs Always-RAG (paired bootstrap + exact McNemar), translated vs
   closed-book on parallel rows (paired). LAG, the en-trained probe and the label sweep need train rows and are
   not computed for any model in this table (14B has none; no substitute). Numbers on 313 rows differ from the
   802-row RQ1 tables for 7B/8B/1.5B by design. Spot-check (tables/size_trend_313_check.csv): closed-book test
   In-Acc recomputed from raw closed_book.jsonl + data/processed answers_en equals size_trend.csv, and the
   matched-row CRC miss/budget/acc equals settings.csv `lang_thr:max_entropy` at alpha = .2, in 12/12 cells for
   the three full models. Runs in make_all (robust pass only) when results/qwen2.5-14b exists, else skipped.

23. **Referee round 3: accuracy-tuned gates and refit-aware LAG - max entropy uncertainty** (analyst, Day 4, ~05:00;
   REFEREE_REPORT.md round 3 MAJOR 1, MAJOR 2, Minor 1/9; analysis/referee3.py; tests/analysis/test_an_referee3.py).
   All post hoc / exploratory.
   - **Tuning rule (MAJOR 1)**, fixed before looking at results and copied from src/baselines/tune_thresholds
     (FLARE/DRAGIN): threshold = the one that maximises In-Accuracy on the tuning rows; ties -> lower retrieval rate.
     Candidates: -inf (always retrieve) and every distinct tuning-row score; decision retrieve iff score > tau (as
     src/conformal); NaN score -> retrieve (as settings_table). Tuning rows = the fold's CALIBRATION fold of that
     language (~160 rows, the same rows CRC uses), so tuned and CRC gates see the same data; gates were never
     trained on them. Gates: LAG per-language (gate_lang), the two-part gate (twopart_lang, the gate results.tex
     recommends) and max entropy. Sensitivity row: max entropy (untrained) tuned on train+cal of the fold. Cross-fit
     = the panel's 5-fold design, fold seed 13 (same held-out scores as crossfit_*.csv; CRC alpha=.2 decisions
     rebuilt here equal crossfit_settings.csv in 24/24 cells, tuned_gates_check.csv). Fixed split: tuned on the
     original cal rows (162/lang), evaluated on the 151 test ids of baseline_tuned.csv. Tests vs Always-RAG: paired
     bootstrap (10,000, decisions fixed) + exact McNemar; Holm over the 18 Indic cells of 7B+8B (3 languages x 3
     gates x 2 models), separately per design. Also: max over budget of the cross-fitted budget curve minus
     Always-RAG (tuned_gates_curve_max.csv; 1,000 within-fold bootstraps; max chosen on the same data, so optimistic).
   - **Seed procedure (MAJOR 2)**. (1) Fold-seed spread: the full cross-fit (English probe + per-language LR gate
     refit in every fold) repeated for fold seeds 1..50; model seed stays 13, so only the partition changes.
     (2) Refit bootstrap, 200 replicates: replicate r uses rng = default_rng([13, r]) (identical draws for every
     model, so model-pooled rows are per replicate); resample parallel question keys with replacement (jointly in
     all four languages) and native rows within each language (n per language stays 802); draw a new fold seed;
     assign folds over the resampled keys so copies of a question share a fold; rerun the cross-fit on the resample
     and record the fold-size-weighted per-fold budget-curve AUC(gate_lang) - AUC(max entropy), exactly as
     crossfit_budget_auc. Inside a replicate the probe's inner C-selection CV and English out-of-fold scores use
     StratifiedGroupKFold over question keys (copies never on both sides); with no copies the lean refit path equals
     scoring.score_all (asserted at fold seed 13, |diff| <= 1e-12, and the seed-13 areas equal crossfit_budget_auc.csv).
     Interval = 2.5/97.5 percentiles of the replicate statistic; share of replicates > 0 reported; two-sided
     "p" = 2 x min(share <= 0, share >= 0). The percentile interval is not bias-corrected.
   - Text checks (referee3_checks.csv): row sets for the LAG gain AUC (151 test vs 313 cal+test); distinct
     tuned-baseline cells (English en_tuned == lang_tuned rows dropped: 32 -> 28) with Holm over the 28; human-label
     agreement unweighted vs stratum-weighted (from analysis/judge.agreement, the code behind judge_agreement.csv).
   - make_all runs A and C on every model (one extra cross-fit per model); B only with --referee3-refit
     (standalone: `python -m analysis.referee3 --parts B`, per-model replicate caches in analysis/cache).
