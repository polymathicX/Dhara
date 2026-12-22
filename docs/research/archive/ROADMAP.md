> Historical September 2026 research notes. For the current protocol and scope, see [the BLP team plan](../BLP_2027_TEAM_PLAN.md). Preserve the original observations and their date.

# Dhara: roadmap from course project to paper

Status: needs-triage
Written: 2026-09-24, from an audit of the repo as of commit 00d3be2.

The course version is finished. This file lists what a reviewer at ACL/EMNLP/LREC
or a legal-NLP venue would reject it for today, and the work that fixes each item.
Items are grouped into phases; within a phase they can run in parallel. Each item
names the evidence from the repo that triggered it.

---

## Diagnosis: what a reviewer sees today

1. **The headline result sits on 36 test questions.** `test_retrieval_v4.jsonl` has n=36.
   "R@10 0.472 to 0.500" is one question. "English-target +8.3pt" is about one question
   out of ~12. No paired-bootstrap CI exists for it. There is also **no run JSON for v6 in
   `results/runs/`**, so it breaks the repo's own "no hand-typed numbers" rule.
2. **The cleanest significant result is the one that got dropped.** Attempt 3
   (`compare_bge_m3_finetuned_anchor_v3_vs_bge_m3_zeroshot.csv`) trained on synthetic data
   only and was scored on all 552 human questions. R@10 +2.5pt, CI [0.5, 4.5], significant,
   and significant on the English slice too. Moving 408 human questions into training
   bought one question of headline movement and gave up the whole evaluation set.
3. **Gold-set reliability is not established.** 512 of 552 rows have one annotator. The
   double-annotation round had n=12 with 0/12 exact-answer agreement. 18 rows were resolved
   by an LLM (`adjudicator = "Codex (LLM)"`). An LLM suggestion column (`llm_suggest`) was
   shown to annotators, and its acceptance rate is not reported. None of the annotators is a
   lawyer. `annotation_mode` is `assisted` on all 552 rows, so the planned unaided subset is
   gone from the final gold.
4. **Relevance is multi-label, but the metric treats it as single-label.** 305 rows list 2–3
   relevant provisions, and people disagree about which provision is "the" answer. The paper
   needs graded relevance (qrels) and Act-level scoring beside section-level.
5. **The baselines are too thin for 2026.** BM25, Word2Vec, and one dense model (BGE-m3)
   with one reranker. Reviewers will ask for mE5-large-instruct, Qwen3-Embedding, jina-v3,
   gte-multilingual, commercial embedders, LLM rerankers, LLM query rewriting, and
   translate-test pipelines.
6. **The register-gap claim has weak and partly contradicting evidence.** The LSTM perplexity
   result points the wrong way at the median (colloquial 89.5 vs formal 100.3). "Median zero
   content-word overlap" is strong evidence. It needs a controlled experiment, not more
   descriptive statistics.
7. **Some explanations in the write-ups are wrong mechanistically.** "LoRA only re-ranks within
   the pool the frozen backbone retrieves" is not how LoRA works: the adapter changes both query
   and passage embeddings. R@100 staying flat is an empirical result, not a structural one.
   Reviewers will catch explanations like this.
8. **The release artifact is stale.** `questions_release_v2.jsonl` still carries the old domain
   labels (`other` = 363), while `gold_verified_v3.jsonl` has the remapped ones (`other` = 119).
   `pii_removed = no` on 388 rows needs a documented check that says "no PII found", not
   "not checked".
9. **Single seed everywhere.** At this data scale, seed variance can be larger than the deltas
   being claimed.
10. **Scope creep in the narrative.** The classification, tagger, and syllabus sections were built
   for the course. In a paper they are either one analysis paragraph or removed.

---

## Phase 0: decide what the paper is (about a week)

- [ ] **Pick the contribution framing.** Recommended: a *resource + findings* paper.
  "DharaQA: citizen questions to Bangladeshi statutes, with a cross-lingual wall." The
  contributions are (a) the corpus of 39k provisions from 1,227 Acts, (b) the human-adjudicated
  question set with graded qrels, (c) the finding that about 60% of the answers citizens need are
  in English-only Acts, so the retrieval problem is cross-lingual as well as cross-register,
  and (d) a benchmark of lexical, dense, reranking, and LLM methods, plus what domain
  fine-tuning does and does not fix. The closest prior work to position against is
  **BSARD** (Louis & Spanakis, ACL 2022: French citizen questions to Belgian statutory
  articles), which uses the same task shape. Also COLIEE statute task, GerDaLIR, LeCaRD, AILA,
  IL-TUR, LePaRD, CLERC, LegalBench-RAG, plus Bangla NLP resources (BanglaBERT, BanglaT5, BLP
  shared tasks).
- [ ] **Pick the venue and back-plan from its deadline.** Candidates: ACL Rolling Review
  (ACL/NAACL/EMNLP 2027), LREC 2027 (a good fit for resource papers), the NLLP workshop
  (Natural Legal Language Processing), the BLP workshop (Bangla Language Processing), JURIX,
  and ICAIL. Check this cycle's dates before planning; do not rely on memory for them.
- [ ] **Write the 1-page claims sheet first.** List every sentence the paper will claim, next to
  the experiment and run JSON that will support it. Anything without support gets cut or
  becomes future work.

## Phase 1: benchmark integrity (critical path, most of the effort)

- [ ] **1.1 Redesign the splits so the test set is large.** Target 300 or more human test
  questions. Option A (recommended): train on synthetic data only, and use all human questions
  for dev and test (for example 100 dev and 380 test, grouped by provision component). This
  matches attempt 3, the design that gave a significant result. Option B: 5-fold
  cross-validation over human questions, grouped by provision component, reporting the pooled
  per_query. Either way, "does adding human training rows help" becomes a separate, clearly
  labelled experiment (a learning curve), not the headline.
- [ ] **1.2 Grow the gold set.** 480 answerable questions is small for a resource paper. Mine
  another 300–500 questions from more newspapers and years to reach about 1,000. Record
  per-source counts (outlets and years) so reviewers can judge the distribution.
- [ ] **1.3 Measure agreement properly.** Double-annotate at least 100 questions blind. Report
  Cohen's κ at Act level, plus set-overlap agreement (Jaccard / F1 over provision sets) at
  section level, because exact-answer κ is the wrong statistic for multi-label answers. Run
  intra-annotator test–retest on 30. Keep the 0/12 pilot figure in the paper as a pilot, not
  as the final number.
- [ ] **1.4 Add legal expert validation.** Have a practising lawyer or law faculty member
  adjudicate a stratified sample of at least 100 questions, and report the agreement between
  student and expert labels. Without this, "gold" is contestable. With it, it becomes one of
  the paper's strengths.
- [ ] **1.5 Remove LLM adjudication from the gold.** Re-adjudicate the 18 Codex rows by a human.
  Report how often the final answer equals `llm_suggest`, on assisted rows vs rows with no
  suggestion. This anchoring statistic is part of the circularity defence.
- [ ] **1.6 Restore an unaided subset.** At least 50 questions annotated with no candidate list
  and no LLM suggestion. Report the candidate-list miss rate and the answer agreement between
  aided and unaided annotation.
- [ ] **1.7 Graded qrels.** 2 = the provision that answers the question; 1 = a related or
  procedural provision; 0 = other. Report nDCG@10, R@k, and MRR, at both Act level and section
  level. Add "right Act, wrong section" as a separate outcome, because the demo already shows
  it (6/20).
- [ ] **1.8 Near-duplicate and leakage audit.** Run MinHash or embedding dedupe across mined
  questions, since newspaper columns reprint. Check synthetic training questions against every
  eval question.
- [ ] **1.9 Freeze a benchmark v1.0** with a fixed split file, a checksum, and one evaluation
  script. Every later number is computed on it, and older populations (480 pool, n=36) are
  retired from the paper.

## Phase 2: baselines reviewers will expect

All baselines run through `Retriever` and `13_eval_dense_index.py` on the frozen benchmark,
with paired bootstrap against the BGE-m3 zero-shot control.

- [ ] **2.1 Lexical:** BM25 tuned on dev (existing); BM25 over an MT-translated query
  (bn→en) against the English Acts; doc2query-style expansion.
- [ ] **2.2 Zero-shot dense:** multilingual-e5-large(-instruct), LaBSE, gte-multilingual-base,
  jina-embeddings-v3, Qwen3-Embedding (0.6B/4B/8B), EmbeddingGemma, and at least one commercial
  API embedder. Apply the correct prefix or instruction for each one (the E5 rule, generalised).
- [ ] **2.3 BGE-m3 full heads:** dense, sparse, ColBERT, and all three combined, each as its own
  row. The earlier hybrid test was confounded with bad translation.
- [ ] **2.4 Rerankers:** bge-reranker-v2-m3 and Qwen3-Reranker zero-shot, plus a listwise LLM
  reranker over the top-20/50. Either fix the trained-reranker regression (0.500 → 0.361) or
  drop it from the paper. Leading suspects: 1 epoch, negatives mined from the wrong model,
  512-token truncation.
- [ ] **2.5 LLM query reformulation,** the modern version of the Topic 4 idea: colloquial Bangla
  rewritten as (a) formal legal Bangla, (b) English legal phrasing, (c) a HyDE-style
  hypothetical provision. Use a strong MT (NLLB-3.3B or an LLM) in place of the banglat5 model
  that truncated the question clause.
- [ ] **2.6 Document-side bridging:** translate the English-only Acts into Bangla (LLM or NLLB)
  and index both languages, or prepend bilingual Act titles (act-title v1 already exists).
  This targets the cross-lingual wall directly and is likely the most interesting experiment
  in the paper.
- [ ] **2.7 An LLM closed-book baseline:** ask a strong LLM to cite the Act and section directly
  with no retrieval, and score its citations. Reviewers will ask why an LLM alone is not
  enough, and this answers it with data (hallucinated citations are expected).

## Phase 3: experiments that make the claims hold

- [ ] **3.1 Seeds:** 3 or more seeds for every trained configuration. Report mean ± sd, and
  run the bootstrap on per-query outcomes averaged over seeds.
- [ ] **3.2 Fine-tuning ablations:** LoRA vs full fine-tune; data source (title-pair, authored,
  human); overlap tier (the §5.3 audit tiers); a learning curve over the amount of synthetic
  data; hard negatives (ranks 5–30 vs random vs none).
- [ ] **3.3 A controlled register-gap experiment,** replacing the perplexity argument. For a
  sample of about 150 gold questions, have humans write a formal-legal-Bangla version with the
  same content, then retrieve with both. The paired difference measures the register gap
  directly with the retriever held fixed. The 70 existing register pairs are a start. For
  perplexity, if it stays in the paper, use an LM trained only on formal corpus text, or a
  pretrained Bangla LM, and report the full distributions.
- [ ] **3.4 A controlled cross-lingual experiment:** for provisions that exist in both a Bangla
  and an English version, compare retrieval of the same question against each version. This
  isolates the language effect from the difficulty of the provision.
- [ ] **3.5 Error analysis:** hand-code 100 or more failures into a taxonomy (cross-lingual miss,
  right Act wrong section, procedural vs substantive provision, multi-provision question,
  annotation error, corpus gap). Report the counts in a table.
- [ ] **3.6 Hubness analysis:** the existing hubness audit is a real finding. Report the
  k-occurrence skew before and after fine-tuning.
- [ ] **3.7 Abstention as selective retrieval:** risk–coverage curves, threshold picked on dev
  and reported on test, with the unanswerable set used for evaluation, not calibration only.
  Run `46_calibrate_abstention.py` properly; the current thresholds are provisional.
- [ ] **3.8 Per-domain and per-risk-tier results,** with CIs. Say which cells are too small to
  interpret.

## Phase 4: release and reproducibility

- [ ] **4.1 Licensing check:** the legal status of redistributing bdlaws text (Bangladesh
  Copyright Act treatment of government works); the newspaper-question paraphrase policy
  (already designed; verify it holds on every released row).
- [ ] **4.2 PII pass:** an automated scan (phone, NID, names, addresses) plus a manual check of
  the released questions. Record the outcome per row.
- [ ] **4.3 Dataset on Hugging Face:** corpus, questions (paraphrased), qrels, splits, and a
  datasheet (Gebru et al.) or data statement (Bender & Friedman). Regenerate the release file
  from `gold_verified_v3` so the domains match.
- [ ] **4.4 Model release:** the fine-tuned adapter with a model card that carries the
  not-legal-advice statement and known failure modes.
- [ ] **4.5 Code:** a single `reproduce.sh` or Makefile that goes from the frozen artifacts to
  every table in the paper. Pin requirements. Tag the release and get a DOI through Zenodo.
- [ ] **4.6 Remove repo clutter from the release branch:** `authored_questions_v1_batch*.py`,
  archived annotation files, and the proposal-reference zip.

## Phase 5: writing

- [ ] **5.1 Structure:** Intro (citizens, English-only statutes, register) / Related work /
  Dataset construction / Benchmark / Methods / Results / Analysis (register, cross-lingual,
  hubness, errors) / Abstention / Limitations / Ethics.
- [ ] **5.2 Cut the syllabus material.** Classification, tagger, and Word2Vec are at most one
  line in the appendix. The LSTM LM appears only if 3.3 makes it meaningful.
- [ ] **5.3 Correct the mechanistic claims** (the LoRA "within-pool" explanation, and any other
  explanation that is not backed by an experiment).
- [ ] **5.4 The ethics statement:** not legal advice; harm from retrieving repealed law (handled
  by excluding it); the risk-tier framing; annotator compensation and conditions; LLM use in
  data creation, disclosed with its scope.
- [ ] **5.5 The negative results as findings:** equal-weight RRF hurting, the retracted leaked
  result as a process lesson (perhaps in the appendix), and synthetic data helping retrieval
  but hurting classification.

---

## Suggested order

1. Phase 0 and 1.1 now. Re-scoring existing runs on a large test set costs no annotation and
   immediately shows whether the fine-tuning claim survives.
2. 1.3–1.7 (annotation) in parallel with Phase 2 (compute). Annotation is the long pole
   because it needs people.
3. Phase 3 once the benchmark is frozen (1.9).
4. Phases 4 and 5 overlap with the tail of Phase 3.

The single highest-value experiment is **2.6 plus 3.4**: showing that bridging the document
language moves the English-target slice, with a CI. The single highest-value data item is
**1.4**, expert validation of the gold set.
