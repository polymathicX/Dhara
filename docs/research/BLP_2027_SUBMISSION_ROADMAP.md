# Dhara → BLP 2027: research assessment and submission roadmap

Prepared 18 November 2026, Asia/Dhaka. Workshop information is a dated snapshot; recheck before registering or submitting. This is a research and planning deliverable, not a claim that the proposed experiments or human reviews have been completed.

**Current team protocol (22 December 2026).** Use the [BLP 2027 team plan](BLP_2027_TEAM_PLAN.md) for Sarwad, Sorup and Sifat's research question, controlled experiments, responsibilities and deadlines. The roadmap below preserves prior research and venue assessment. The [related-work review](BLP_2027_RELATED_WORK_AND_DESIGN.md) covers the closest methodological precedents.

## Direction update — 22 December 2026

**Reframe Dhara around reference recovery under linguistic and structural changes.** The working research question is whether moving from structured legal questions to everyday Bangla makes the same statutory references harder to recover, and how much effective Act routing can recover. The goal is a controlled retrieval study with a credible external reference source and a clearly characterized citizen-question evaluation. Avoid positioning Dhara as a high-accuracy legal-advice system.

New completed diagnostics:

| Experiment | Result | Implication |
|---|---|---|
| BGE-M3 and EmbeddingGemma 2 rank fusion, legacy 480 | Hit@10 40.63%, actual Recall@10 29.41%; Qwen reranking lowers both. [Paired analysis](../../results/runs/hybrid_rerank_analysis_v1.json) | Candidate union helps and ranking quality remains a bottleneck. |
| Faithful question-only English translations of dev36 | Overall Hit@10 remains 38.89% for original, translated and dual RRF BGE. English-target Hit@10 rises from 1/14 to 3/14 for translation and dual RRF. The original queries re-encode with cache cosine ≥0.9999998; neither input language is truncated. [Dev diagnostic](../../results/runs/development_retrieval_diagnostic_v1.json) | Translation alone did not solve the problem; the small English-target change needs confirmation. |
| Act routing diagnostic, dev36 | Providing the gold Acts yields 80.56% Hit@10 and 61.11% Recall@10, compared with 38.89% and 27.31% for direct BGE. Expanding candidates using predicted Act centroids did not improve overall Hit@100 at the same budget. [Dev diagnostic](../../results/runs/development_retrieval_diagnostic_v1.json) | Accurate Act routing has potential. The oracle uses labels and is a diagnostic rather than an achieved system. |
| External NLLP 2026 supplied-law control | 132 of 150 published reference IDs map to Dhara's sections, equally distributed between Bangla and English questions. The remaining 18 refer to schedules, excluded by the mapping rule. [Mapping](../../results/runs/mahadi_control_mapping_v1.json) | Reuse an existing reviewed source-citation task rather than depending solely on our inferred citizen labels. |
| Fixed BGE baseline on 132 mapped external question stems | Hit@10 78.03%, Hit@100 92.42%, Bangla-query Hit@10 66.67%, English-query Hit@10 89.39%. With gold Act, Hit@10 93.94%. [External baseline](../../results/runs/mahadi_control_baseline_v1.json) | The same index and encoder can recover many structured references. This separate task differs in query origin, law coverage, and number of references, so the gap cannot be attributed to language or register alone. |

The control is from [Mahadi et al., NLLP 2026](https://aclanthology.org/2026.nllp-1.24/). Its machine-generated multiple-choice questions had answer keys independently checked against cited provisions by legally trained reviewers. The [published repository](https://github.com/m-mahadi/bangladesh-legal-qa) licenses its original contributions CC BY 4.0. Our mapping retains only explicit identifiers, excludes schedules, and does not validate current law or completeness of relevance. The baseline consumes stems alone, without options or supplied law. The external population has now been explored with a fixed baseline; do not describe it as an untouched test. Use it as a source-controlled evaluation and document exposure of all models. The [matched-subset check](../../results/runs/citation_control_comparison_v1.json) has very small samples and cannot establish causation.

**Next committed workstream (proposed, with a decision checkpoint on 4 January):**

1. Define a paired transformation task. Select self-contained source questions under a predeclared criterion, preserve the source's cited reference, and create faithful English and everyday-Bangla versions. Record question versions and group by reference/provision for development and any new evaluation split. Have a Bengali reviewer check semantic equivalence and obtain legally trained review of any transformation whose applicability is uncertain. Keep the original citizen set and source-controlled set separate.
2. Repair question extraction and establish label reliability for a bounded citizen subset. Development records already show context-dependent fragments and an unrelated answer prefix. Prepare source-evidence packets for qualified review. Without such review, use citation recovery and textual evidence claims rather than an exhaustive citizen gold benchmark. Do not regenerate labels to favor a model.
3. Develop an actual Act router using Act titles, summaries and candidate-aware issue matching, retaining direct retrieval as a fallback. Compare direct BGE, fixed dual query/RRF, Act-aware retrieval and one reranker on development data with matched budgets. The gold-Act diagnostic shows why this is worth testing. A centroid expansion did not solve it. Mina already uses Act-to-section retrieval, so the paper's contribution must come from the controlled evaluation and any verified new method, beyond using two stages. [Mina](https://arxiv.org/abs/2511.08605).
4. Freeze the method and evaluation protocol before retrieving the paired variants or any newly reviewed confirmation labels. Report Hit@k, true Recall@k, nDCG, candidate coverage and all-reference completeness. Report paired differences with appropriate question/provision-grouped uncertainty; the external language groups as released are different questions. Use a held-out evaluation beyond the repeatedly inspected legacy development and test questions where feasible.

**Decision checkpoint:** if source-controlled transformations are reliable and the Act router improves retrieval or establishes a repeatable, specific failure, pursue a focused regular BLP paper. If neither a reliable new evaluation nor a defensible controlled finding is available by early January, reduce scope to a smaller credible contribution or move effort to a BLP official shared task with organizer-supplied labels. Do not spend the remaining weeks chasing an arbitrary 80–90% threshold. The [CFP](https://blp-workshop.github.io/cfp) still lists 15 February 2027 as the deadline; aim to finish the evidence and manuscript by 7 February.

**Annotation feasibility update: 21 December 2026.** The authors report that they lack law training. The pilot below must therefore be an evidence-preparation and domain-review pilot; two non-lawyer authors agreeing, or an AI assistant reviewing its own proposals, does not establish expert-verified gold labels. The assistant can prepare provisional citation mappings and review packets. Use qualified domain review for any subset described as expert-reviewed, or explicitly narrow the task to recovery of published source citations with incomplete relevance judgments. Do not commission the proposed 200+40 fresh questions before establishing a feasible labeling protocol. Existing data support starting controlled model comparisons while this audit proceeds; the volume needed for reliable adaptation is not established. See [verified annotation precedents](legal-annotation-feasibility-2026-12-21.md) and the [bounded AI review pilot](ai-annotation-review-pilot-2026-12-21.md). This update takes precedence over the annotation assumptions below.

**Execution update: 15 December 2026.** The plan below starts from the current date and takes precedence over the November schedule and optional work in the original roadmap. The regular CFP was rechecked today: submission remains 15 February 2027, 23:59 AoE, with the general submission portal still TBA. That leaves 62 calendar days to the published submission date; the internal deadline remains 12 February. [Current CFP](https://blp-workshop.github.io/cfp).

## 0. Execute from 15 December: one defensible Dhara paper

### Outcome and scope

Target a regular eight-page resource-and-analysis paper, with a four-page focused paper as a scope option. The page lengths are CFP limits; the dataset sizes, experiment list and dates below are team planning targets. Do not treat them as organizer requirements or a guarantee of acceptance.

Use the working title **Dhara: Benchmarking Citizen-to-Provision Retrieval over Bangla and English Bangladeshi Statutes**. The intended contribution is a reviewed, reproducible retrieval resource plus evidence about language and retrieval granularity. The existing Act-gain/provision-loss result is exploratory until the new checks and replications support it.

The companion [claim and evidence sheet](blp-2027-claims.md) is the starting manuscript outline and records which proposed statements are supported, exploratory, or unsupported.

| Proposed claim | Existing support | Evidence still needed |
|---|---|---|
| Dhara supplies a usable citizen-to-provision evaluation resource | Corpus, questions, qrels and scripts exist | Independent label checks, honest provenance, privacy/rights review, immutable release manifest |
| English-target questions are harder in this collection | Existing language-sliced results | Strong independent multilingual baseline, reviewed labels, denominators and uncertainty; avoid a causal language claim without a controlled intervention |
| Adaptation can improve Act identification while damaging provision ranking | Synthetic-only attempt4 on legacy data | Matched-control reruns, three training seeds, confirmation evaluation and exposure accounting |

Do not add generation, speech input, a new frontend, new classifiers, a larger model catalogue, or full fine-tuning for this submission. Do not describe a threshold as demonstrated legal safety. A new hierarchical method is optional; a validated resource and replicated diagnostic can be the contribution without a new architecture.

### Two workstreams and ownership

Assign one active author to **data and annotation** and the other to **experiments and evaluation**, assuming two active authors. Both begin writing immediately and cross-review each other's work. Confirm actual availability rather than inheriting the original four-person course allocation.

The data owner coordinates the annotation pilot, records real annotator identities and candidate exposure, recruits legal review, checks source/date applicability, and prepares the release. The evaluation owner freezes the experiment protocol, checks templates and split exposure, runs reproducible models, and generates tables. A legal collaborator validates labels according to an agreed scope; report whether that covers every item or a sample. Credit follows actual contributions.

Keep a per-author contribution log: question sourcing, annotation protocol, independent labels, code, model runs, analysis and writing. This will support an accurate authorship statement and specific research recommendation letters. No recommendation letter or authorship position substitutes for substantive work.

### Data: repair first, then confirm

During the first week, run a **30-question independent annotation pilot**, with previous gold answers and LLM suggestions hidden. Include Bangla, English and mixed targets and both easy and ambiguous scenarios. Preserve both original annotation sets, measure agreement before adjudication, and record the time required. Existing authors may remember old questions; describe that limitation rather than calling the recheck memory-free.

For legacy triage, begin with the audit's **18 LLM-adjudicated rows** and **19 advocate-consistency disagreements**. These lists may overlap and are not a complete error inventory. Have humans resolve them and sample the remaining labels, with legal expertise where available. Reattributed project credits must not obscure actual annotator identity or independence.

Working target, subject to pilot capacity: **200 new answerable questions and 40 new unanswerable cases**. Source genuinely new citizen questions, deduplicate against all existing questions/training pools, label independently, and obtain expert adjudication/review with explicit coverage. Keep at least 50 fresh items unaided by suggested provisions. Unanswerable means no supported answer under the declared corpus/date, not merely that an annotator failed to find one.

Put the new confirmation labels with a custodian. Do not use them for training, hard-negative mining, prompt examples, model selection, threshold calibration or demo examples. Development can use the previously inspected collection, but preserve model-specific training exposure and do not describe that legacy collection as a clean final test.

Before training, the custodian must apply the declared held-out-provision exclusion to training positives and mining, without exposing test labels for tuning. If existing checkpoints already saw some confirmation provisions as supervised positives, disclose the exposure, report the appropriate sensitivity slice, or rerun a training variant excluding them. Do not call synthetic-only training automatically provision-unseen.

If the pilot or expert schedule cannot support 240 new cases, reduce the target before collecting scores and state the resulting precision limit. If no credible new confirmation set is possible, use a narrower exploratory analysis with qualified labels. A short paper is a smaller contribution, not permission to use unreliable ground truth.

### Experiments: the minimum useful set

Run these on the same versioned corpus and qrels, with model-specific preprocessing and matched templates for adaptation comparisons:

1. Tuned BM25.
2. Zero-shot BGE-m3.
3. One independent multilingual embedder, selected on development data and available hardware.
4. Synthetic-only BGE-m3 LoRA using the same input template as its zero-shot control, with **three seeds**.
5. One zero-shot reranker over a fixed first-stage shortlist, if candidate quality and compute support it.

Keep the served v6 model as a secondary comparison restricted to questions it did not train on. It is not the automatic headline model. Preserve provision-level scoring after deduplicating sub-chunks and retain the exact candidate text used by any reranker.

Select **provision nDCG@10** as the primary ranking metric. Report Hit@5/10, true Recall@10, MRR@10, Act hit/recall, and right-Act/wrong-provision outcomes. Show English/Bangla/mixed slices with sample sizes. Distinguish seed variability from paired evaluation uncertainty and account for dependent questions in the uncertainty analysis where feasible.

Translation and hierarchy are second-priority experiments. Add a translation-only control if making a stronger language explanation. Add predicted-Act retrieval followed by section ranking only after the core results reproduce; include direct provision retrieval and an explicitly labelled oracle-Act upper bound. Cut these additions first if annotation or writing slips. A failed improvement can remain a useful diagnostic result.

### Existing code to reuse, and the small changes needed

| Existing artifact | Reuse | Needed before new paper runs |
|---|---|---|
| `scripts/77_build_dense_index_cpu.py` | Resumable index building and existing templates | Explicit new corpus/query inputs; freeze tokenizer/model revision, normalization, template and lengths |
| `scripts/78_unified_benchmark.py` | Per-query scoring, multi-relevance metrics and paired comparisons | Parameterize legacy-only input paths; supply explicit run IDs and exposure manifests; preserve metric parity on the legacy fixture |
| `scripts/79_gold_audits.py` | Label, duplicate, privacy and release-consistency checks | Accept new artifact/output paths; current entry point writes `gold_audits_v1.json`, so do not rerun it against revised data as-is |
| `scripts/80_register_pair_probe.py` | Exploratory register diagnostic | Reuse only if controlled register claims remain in scope; human-check semantics and added legal cues |

No edits to these scripts were made for this plan. Do not rename a human-trained system to bypass the evaluator's current name-based population restrictions. The implementation should derive allowed populations from declared training exposure rather than trusting an arbitrary model alias. Preserve all old v1 run artifacts and create new versioned outputs for every new experiment.

### Revised calendar and exit criteria

| Dates | Deliverable | Exit criterion |
|---|---|---|
| **15–21 Dec** | Claim/evidence sheet, author roles, expert invitation, 30-item pilot, manuscript outline | Written protocol and actual annotation timing; legacy numbers labelled exploratory |
| **22 Dec–4 Jan** | Fresh-question collection and independent annotation; legacy triage; evaluator preparation | Agreement/adjudication records, source/date policy and confirmation-set custody; use the pilot to revise workload |
| **5–11 Jan** | Finish confirmation labels, freeze artifacts and manifests; complete core dev baselines | Fixed corpus/qrels, no unexplained exposure, minimum baseline table available |
| **12–18 Jan** | Three-seed adaptation, bounded diagnostics, error analysis; choose full versus short scope | Model search ends; primary comparisons, inference settings and thresholds fixed |
| **19–25 Jan** | Final confirmation evaluation and script-generated results | Per-query records retained; no test-driven retuning; deviations documented |
| **26 Jan–1 Feb** | Complete manuscript, data/model statements and release package | Every headline traceable to a run, population and uncertainty statement |
| **2–7 Feb** | Independent manuscript review and reproduction check | Resolve unsupported claims, anonymity leaks and reproducibility failures |
| **8–12 Feb** | Final PDF, author metadata, supplement and submission | Format checked, anonymous artifacts checked, receipt verified when portal is open |
| **13–15 Feb** | Submission contingency | Meet the published deadline; do not use the buffer for new methods |

Start writing during annotation: task definition, source/provenance, related-work matrix, and evaluation protocol do not require final scores. Put explicit placeholders in the abstract for unconfirmed results. A six-section working outline is motivation/task; related work; corpus and annotation; protocol/methods; results and diagnostics; limitations/responsible release. Do not retrofit the course syllabus into the paper.

By **4 January**, if annotation reliability or legal review remains unresolved, reduce the benchmark scope and the claims. By **18 January**, stop adding methods. Select full versus short based on a coherent supported contribution, not the number of experiments performed. Before finalizing, review contribution, clarity, experimental strength, evaluation completeness and method soundness; unresolved weaknesses belong in the limitations or require a narrower claim.

### Shared tasks and submission administration

The default is **one regular Dhara paper**. Shared-task participation is optional and should not start a second critical path unless another person has a separate budget and ownership. If one is already underway, freeze a modest entry while protecting annotation and writing. Task deadlines and permissions were not refreshed in this execution update; check the individual task before acting. The old November allocation is not a requirement to do both.

Prepare author identities and accounts early, but the regular submission platform remains TBA in the checked CFP. Follow the final portal instructions when published. Confirm reference/appendix allowances and participation arrangements; do not assume ARR submission is required. Do not submit the overlapping Dhara paper to IDAA while pursuing an active BLP review route without resolving the venues' rules and withdrawal requirements.

The final anonymous package should contain the manuscript, shareable corpus/question manifests, qrels/splits, annotation protocol and reliability report, fixed configurations, per-query predictions, table-generation commands, environment lock and model revisions. Keep restricted source text, identifying narratives and private annotation records out of public bundles. Verify redistribution permissions rather than assigning one license to all inputs.

**First seven-day work queue:** finalize the one-page claims sheet; name the two owners and secure legal-review availability; prepare and complete the 30-item pilot; specify the confirmation protocol and exclusions; verify existing result/template parity; draft the paper outline and dataset section. These are more valuable now than another model training attempt.

Resource assumptions are pending the team's reply about weekly hours, GPU access and legal-review support. No experiments, annotation, outreach, registrations, uploads or paper submissions were performed in this planning update.

## 1. Recommended outcome

Prepare **one regular Dhara resource and diagnostic research paper**, with an optional **separate Task 2 system paper**. Target a full paper if the annotation and evaluation gates below pass; use a focused short paper if only one finding is convincingly validated. Explore all three shared tasks now, but commit to at most one unless additional people can own the others.

Dhara fits BLP's interest in Bangla resources, evaluation, practical applications, multilingual adaptation, and trustworthy systems. A retrieval-only project fits without adding an agent or generation layer. The workshop is co-located with NAACL 2027; workshop acceptance is a workshop publication, not acceptance into NAACL's main research track. See the [official workshop](https://blp-workshop.github.io/) and [CFP](https://blp-workshop.github.io/cfp).

The most defensible paper is currently **about the difficulty of finding the exact provision**, and the distinction between identifying the right Act and identifying its operative provision. The current evidence does **not** establish that v6 fine-tuning closes the register or language gap.

Suggested working title: **“Dhara: Benchmarking Citizen-to-Provision Retrieval over Bangla and English Bangladeshi Statutes.”** An alternative, if the trade-off replicates: **“Finding the Right Act Is Not Enough: Diagnosing Bangla Citizen-to-Provision Retrieval.”** These are proposed titles, not claims of novelty.

## 2. What was inspected, and how to read the evidence

The original proposal and implementation guide were consulted for intent and contracts. Current evidence was traced through README, CONTEXT, PROJECT_REPORT, DEFENSE_PREP, TECHNICAL_DEEPDIVE, PROJECT_STRUCTURE, PIPELINE, TECH_STACK, both annotation guides, the prior question-source research, relevant DECISIONS entries, and the existing paper roadmap and September results in `.scratch/paper-roadmap/`. Targeted code reading covered metrics, unified benchmarking, indexing, and audit scripts; this was not a full source review.

The installed Graphify CLI produced a **local AST graph of `src/`: 22 code files, 352 nodes, 777 edges**. It was queried for the evaluation/service/schema path. This graph maps code structure; it does not validate annotation quality or establish experimental correctness. Documentation was read directly rather than sent to a semantic extraction service.

```powershell
graphify extract src --code-only --no-cluster --out .scratch/blp-research --max-workers 2
graphify query 'retrieval evaluation metrics service' --graph .scratch/blp-research/graphify-out/graph.json --budget 1800
```

Evidence precedence for this assessment:

1. Existing machine-generated result tables and run JSONs, with their named populations and scoring conventions.
2. The 26 September decision entry and `.scratch/paper-roadmap/RESULTS_2026-09-25.md`.
3. September course-facing reports, which remain valuable for architecture and history but predate the unified audit.
4. Proposal/implementation plans, which describe intended work rather than completed work.

The starting tree already contained modified DECISIONS.md and untracked scripts/results from the earlier paper-preparation work. They were read and preserved. No model was trained, no gold file was modified, and no old experiment was rerun for this report.

## 3. Venue and calendar

The CFP allows full/short/shared-task papers of 8/4/4 pages, with double-blind review and official ACL formatting. Submission is **15 February 2027, 23:59 AoE**; notification is 26 March and camera-ready 16 April. The exact workshop day, submission portal, and ARR route remain unannounced. [Official CFP](https://blp-workshop.github.io/cfp).

The submission cutoff converts to **16 February 2027, 17:59 Bangladesh time**. Use **12 February** as the team's internal deadline; do not plan around the conversion. From 18 November to 15 February there are 89 calendar days, roughly thirteen weeks. These are calendar calculations, not additional organizer commitments.

The [shared-task page](https://blp-workshop.github.io/sharedtasks) says OpenReview will be used for system papers, with its link forthcoming, and advises every author to obtain an account early. Non-institutional-email accounts may need up to two weeks. The regular CFP's portal remains TBA; do not assume a live form exists.

Task-specific registration and prediction deadlines occur before paper submission. See the companion [official requirements investigation](blp-2027-official-requirements.md) for task details and source conflicts. Confirm whether references, limitations, ethics, and appendices count toward the regular-paper page limit; the CFP does not settle all of those boundaries. Confirm presentation/registration requirements and remote options when published. Do not purchase travel on the assumption that the workshop has announced them.

## 4. Current scientific readiness

### 4.1 What already exists

The corpus statistics file reports **39,484 chunks, 35,938 distinct provisions, and 1,227 Acts**. These units must remain distinct in the paper. Calling 39,484 “provisions” would overcount sections split into sub-chunks. Corpus source material includes BLAD plus portal completion and processing; describe this as reuse/enrichment and a derived benchmark, not an entirely original national statute collection.

The current gold pool contains 552 rows: 480 answerable and 72 labelled unanswerable. The answerable language slices are 301 English-target, 98 Bangla-target, and 81 mixed. Thus **62.7% of this collected answerable sample** has English-only target labels. This is not evidence that 62.7% of all Bangladeshis' legal needs concern English statutes. Newspaper sampling and the label construction constrain that interpretation.

The project already has provision-aware deduplication, raw/normalized text separation, BM25 and dense retrieval, a served v6 system, per-query run artifacts, multi-relevance scoring, paired comparisons, and leakage/audit tooling. Preserve these; the publication path does not require rebuilding the application.

Sources: [corpus statistics](../../results/tables/corpus_stats.csv), [unified benchmark](../../results/tables/unified_benchmark_v1.csv), [gold audit](../../results/runs/gold_audits_v1.json).

### 4.2 The important correction to the headline

The existing scorer's `R@k` measures whether **any** gold provision appears in the top k: call it **Hit@k** in the paper. Its `Recall@10` column separately measures the fraction of all relevant provisions recovered. Binary nDCG@10 also exists; graded relevance has not yet been collected.

| Existing comparison | Population | Observed result | Interpretation |
|---|---|---|---|
| v6 vs its template-matched zero-shot control | 72 dev+test questions | Hit@10 0.4444 → 0.4583; +1.39 percentage points, 95% paired CI [0.00, 4.17] | One additional hit; not significant under the script's CI rule |
| Same pair, English slice of test36 | 12 questions | 0.3333 → 0.4167 | The advertised +8.3 points is one question |
| Synthetic-only attempt4 vs matched Act-title control | 480 answerable questions | Act Hit@10 0.5938 → 0.7083; +11.46 points, CI [7.50, 15.42] | Existing query-level bootstrap supports an Act-level gain |
| Same pair | 480 answerable questions | Provision Hit@1 0.1292 → 0.0792; −5.00 points, CI [−7.92, −1.87] | Exact first-position provision retrieval regresses |
| Same pair | 480 answerable questions | nDCG@10 0.1802 → 0.1449; delta −0.0354, CI [−0.0574, −0.0137] | Multi-provision ranking also regresses |

Source: [paired comparison CSV](../../results/tables/unified_benchmark_v1_compare.csv). Values here are transcribed from the existing scripted output, not newly estimated. “Significant” refers to that script's query bootstrap, not a completed replication or correction for all exploratory comparisons.

The exact old test36 comparison is template-matched and internally fair. It is simply too small to carry the advertised gain. Other historical comparisons mix document templates and provision mappings. Avoid claiming that *all* of the original result was a template error.

The 72-question set combines development and test questions. It is **held out from training**, but development results were available during model selection. It is not a pristine final test set. Similarly, the 480-question pool has been repeatedly analyzed, and 408 of those human questions trained v6. The attempt4 comparison can be described as human-question-unseen training evaluation after provenance verification; the pool cannot now be called untouched confirmation data.

### 4.3 Other findings that change the roadmap

| Finding in existing artifacts | Consequence |
|---|---|
| 512/552 rows have one recorded annotator; 18 rows have LLM adjudication; all 552 are marked assisted | “Human-adjudicated gold” needs a qualified account and further independent review |
| Earlier contributor identities were merged for project credit | Restore truthful annotation provenance independently of paper author credit; do not calculate reliability from renamed identities |
| 305/480 answerable questions have 2–3 relevant provisions; 207 span multiple Acts | Report multi-relevance and cross-Act completeness; exact-set agreement alone is insufficient |
| 353/552 public-release domain labels differ from current gold | Create a new release version and verify row-by-row consistency |
| Top-score answerability AUROC is approximately 0.55–0.57 | A cosine threshold is not demonstrated legal safety; report the weak signal |
| The 70-pair register pilot does not show a clear dense Hit@10 benefit from formal rewriting | Retire “register causes the failure” as an established causal explanation |
| 16/70 formal rewrites add Act/section marker words | Rewrite effects may mix register changes with added legal cues |
| The heldout72 English share is 36.1%, versus 62.7% in all480 | The small held-out set underrepresents the motivating English-target population |
| A provision-sharing component has 386 rows in the documented split history | A large, balanced, provision-disjoint test cannot be obtained just by asking for a new random seed |

Sources: [gold audit](../../results/runs/gold_audits_v1.json), [abstention table](../../results/tables/unified_benchmark_v1_abstention.csv), [register probe](../../results/runs/register_pair_probe_v1.json), [technical split explanation](../TECHNICAL_DEEPDIVE.md).

Two existing explanations should be corrected when paper-facing documents are revised. LoRA can change query and passage representations and therefore candidate recall; equal Hit@100 before/after training does not prove that LoRA can only reorder a fixed pool. A zero median token overlap also does not by itself isolate register: an English answer to a Bangla question has a script/language mismatch, and a narrative question differs from a normative rule even in the same register. Compute overlap within language and use controlled comparisons.

No duplicate above a chosen character-similarity threshold is useful screening evidence, not proof that semantic leakage is absent. Likewise, newspaper-reply consistency is not independent expert validation, and a clean regex PII scan does not exclude names or identifying narratives.

## 5. Positioning against prior work

| Primary source | What it already covers | What Dhara must add or distinguish |
|---|---|---|
| [BSARD, ACL 2022](https://aclanthology.org/2022.acl-long.468/) | Citizen-style French questions mapped by jurists to Belgian statutory articles | Bangla-query retrieval across Bangla/English Bangladesh statutes; provision-level labels and verified language/granularity diagnostics |
| [BLAD](https://arxiv.org/abs/2607.17111) | 1,484 structured Bangladeshi Acts with language, section, repeal, and historical metadata | Derived provision retrieval benchmark, parsing/QA changes, query annotations, and experiments; explicitly credit upstream collection |
| [MINA, Findings ACL 2026](https://aclanthology.org/2026.findings-acl.1295/) | Multilingual Bangladesh legal assistance with RAG/tools and Bar Council evaluation | Retrieval-only citizen questions with directly scored provision evidence; do not equate exam-answer accuracy with retrieval Hit@k |
| [Bangladesh bilingual legal benchmark, NLLP 2026](https://aclanthology.org/2026.nllp-1.24/) | Legal model adaptation and controlled supplied-context use | Citizen-scenario evidence retrieval rather than MCQ answer production; separate encoder, scoring, and corpus effects |
| [LegalRAG](https://arxiv.org/abs/2504.16121) | Bilingual QA over Bangladesh Police Gazettes | Statutory corpus and provision relevance judgments; this source is not the same Bar Council task as MINA |
| [Beyond Chunking, NORA 2026](https://aclanthology.org/2026.nora-1.8.pdf) | A law subset with 735 Acts and 1,100 queries, evaluated in an Act-identification setting, alongside other domains | Exact-provision retrieval when the citizen need does not provide the target Act; compare label granularity, explicit Act cues, query provenance, and overlap |
| [Law-in-force retrieval, AACL 2026](https://aclanthology.org/2026.aacl-long.42/) | Authority, temporal validity, and support as distinct retrieval requirements | A dated Bangladesh snapshot with explicit amendment/repeal limitations; avoid claiming that static repeal filtering guarantees current legal validity |

The NORA paper is newer than Dhara's September literature notes and is a particularly important addition. Its law evaluation names or identifies target statutes; that differs from discovering an unnamed operative provision. This distinction is promising positioning, not permission to claim that no Bangla legal benchmark exists. Inspect its released data and compare overlap before any “first” claim.

Make a one-page novelty matrix by 25 November: jurisdiction, query source, whether Act names appear, corpus language, answer unit, independent legal review, release access, and evaluation design. Do not compare raw scores across different corpora. “No generation” defines a measurable task boundary; it is not sufficient novelty by itself.

## 6. Benchmark integrity: the critical path

### 6.1 Preserve the old benchmark and create a confirmation set

Keep current artifacts and results immutable. Treat all480 as a **legacy diagnostic collection**, not a newly sealed test set. Choose methods and thresholds on development data. Before seeing new test labels or scores, freeze model selection, prompts, metrics, and planned comparisons.

Preferred publication design:

1. Re-audit the legacy 552 rows, preserving original provenance and separating unsupported labels.
2. Build **150–250 fresh answerable questions plus 30–50 fresh unanswerable cases**, sourced from new articles/time periods and deduplicated against all existing question and training pools. These are recommended workload targets, not a workshop minimum or a guarantee of power.
3. Independently double-annotate the fresh set, then have a legal expert resolve disagreements and review high-risk labels. Keep a clearly marked unaided subset of at least 50 questions.
4. Keep this confirmation set out of training, negative mining, prompt examples, demo examples, calibration, and model selection. A custodian retains labels until one final evaluation.
5. Report the natural language/domain mix and a deliberately balanced diagnostic slice separately; do not silently replace the real distribution with a balanced one.

If a fresh set cannot be finished, submit a narrower resource/analysis paper that explicitly reports repeated use of the legacy collection. A short paper does not remove the need for credible labels. Neither a new filename nor a new split makes old, inspected questions unseen.

Decide which generalization question each experiment measures. Question-unseen evaluation permits training on other questions about the same provision; provision-unseen evaluation excludes those provision positives; Act-unseen evaluation is stricter again. Report them distinctly. Under the repository's current held-out-provision policy, exclude final-test provisions from synthetic training and mining as required. If testing seen-provision deployment separately, record that protocol explicitly instead of silently changing the invariant. Do not discard the 386-row component merely to obtain attractive language proportions.

The existing attempt4 diagnostic includes 45 questions whose gold provisions were synthetic training positives; the audit's 435-question sensitivity slice excludes them. Report this distinction. “No human training questions” is not synonymous with “no exposure to the relevant provision.” The indexed corpus itself is allowed retrieval material; the prohibited leakage concerns held-out supervision and evaluation-driven selection.

### 6.2 Annotation protocol and acceptance evidence

Start with a 30–50-item pilot before allocating the full workload. Two annotators label independently without each other's answers or LLM suggestions. Log actual annotator IDs, date, confidence, source access, candidate exposure, answerability, applicable date, relevant provisions, and short rationale. Keep author-credit records separate from annotator identity.

Prioritize the 18 LLM-adjudicated rows, the 19 advocate-consistency disagreements flagged by the audit, low-confidence cases, English-target provisions, and high-risk questions. Those lists are triage aids, not proof that the remaining labels are correct. Recruit a practising lawyer or law-faculty collaborator for substantive validation; an LLM cannot serve as the final independent expert.

Use provision-set precision/recall/F1 or Jaccard alongside exact match; use categorical agreement for answerability and carefully defined single-label decisions. Do not apply ordinary Cohen's kappa directly to arbitrary multi-Act sets. Report pre-adjudication agreement and post-adjudication resolution separately, with sample sizes and uncertainty. State training, qualifications, compensation or volunteer conditions, and remaining disagreement.

Introduce graded qrels only if humans can consistently distinguish operative support from related background: 2 = directly answers, 1 = useful supporting provision, 0 = not relevant. Include minimum evidence sets when several provisions are jointly needed. Current binary nDCG can remain the minimum if graded labeling proves unreliable; do not manufacture grades from model ranks.

For negatives, distinguish out-of-corpus procedural questions, insufficient facts, nonlegal requests, historical/current-law mismatch, and true no-answer cases. “I could not find it” is not evidence that no answer exists. Retain uncertain cases as uncertain, rather than teaching abstention against missed answers.

### 6.3 Relevance completeness and corpus QA

Pool results from lexical, multilingual dense, translated-query, and reranked systems. Humans judge a manageable pooled shortlist with model names/ranks hidden; include random negatives and unaided search for a subset. Record unjudged candidates rather than silently treating a limited qrel set as complete truth.

Audit a stratified 100-provision sample across both languages, long/sub-chunked sections, amendments, footnotes, and repeal markers. Verify citation, text boundaries, parent provision mapping, URL, and snapshot date. Report which errors were corrected in a new corpus version. Historical newspaper questions may refer to laws in force when published: specify whether labels answer for the article date or the frozen corpus date, and have experts check replacements. Excluding repealed provisions alone does not settle temporal applicability.

## 7. A bounded experimental programme

### 7.1 Minimum comparison set

| Priority | Experiment | Question answered | Control needed |
|---|---|---|---|
| Required | Tuned BM25 | What does lexical matching recover? | Same corpus/qrels; tune only on dev |
| Required | Zero-shot BGE-m3 | Existing multilingual reference | Match document template, lengths, normalization, pooling |
| Required | One independent modern multilingual embedder | Does the diagnosis depend on BGE-m3? | Use checkpoint-specific instructions and preprocessing |
| Required | Synthetic-only BGE-m3 LoRA, three seeds | Does Act gain/provision loss replicate? | Same base/template and explicit positive-provision exposure |
| Required | Translation-only query baseline | How much is attributable to query/document language? | Freeze translator; no gold Act/section in prompts; inspect truncation |
| Required | Zero-shot reranking on a fixed shortlist | Is fine provision discrimination recoverable? | Same first-stage candidates; report candidate recall ceiling |
| Conditional | Act retrieval followed by within-Act provision ranking | Does the observed granularity trade-off suggest a useful design? | Predicted Acts at inference; oracle-Act condition only as labelled upper bound |
| Optional | Human training learning curve, document-side translation, full BGE heads | What additional mechanism matters? | Only after the minimum suite and annotation gates pass |

For the independent embedder, a reasonable bounded choice is multilingual-E5-large-instruct or Qwen3-Embedding-0.6B, selected after a small development pilot and hardware check. Their official [E5 model instructions](https://huggingface.co/intfloat/multilingual-e5-large-instruct) and [Qwen implementation](https://github.com/QwenLM/Qwen3-Embedding) differ. The existing blanket `e5 → query:/passage:` helper is insufficient for every instruct variant: do not evaluate a new checkpoint with guessed prefixes.

Do not launch a dozen embedding families, commercial APIs, full fine-tuning, and many 8B models because an older roadmap listed them. One independent strong model and clean controls add more evidence than an unfinished model catalogue. Keep Word2Vec as an optional historical floor; course classifiers, taggers, perplexity, and provision summarization need not occupy the main paper.

### 7.2 Test the hierarchy without assuming it will help

Use max-pooled section scores as a transparent Act-ranking starting point, retrieve a small dev-selected number of Acts, and rank their provisions using an existing zero-shot section scorer/reranker. Include direct provision retrieval with the same section scorer. Add oracle-Act evaluation to measure remaining within-Act difficulty; label it unavailable at deployment. Multi-Act questions require coverage of all necessary Acts, so report both any-Act hit and relevant-Act recall. Do not feed gold Act IDs into the submitted system.

The previous trained-reranker regression is an existing negative result, not a mandatory debugging project. Test zero-shot reranking first. If a retrained variant is attempted, preserve the specific retrieved chunk, inspect positive/negative correctness and truncation, and use candidates mined from the relevant training checkpoint. Mining hard negatives from an earlier version of a trained model is a standard possible method; it is not inherently circular when restricted to training data. A provision positive for one question is not automatically positive for every question, either: distinguish false-negative safeguards from a universal relevance rule.

### 7.3 Separate language, register, and abstraction

The existing paired-register probe is exploratory and LLM-authored. Validate or replace 50–100 pairs with human rewrites that preserve facts and add no answer-identifying cues. Analyze Bangla-target examples separately, because formal Bangla remains cross-lingual when the provision is English.

For a language intervention, manually validate a manageable sample of English provisions translated into Bangla, or queries translated into English, while keeping the underlying question and target provision constant. Translations are experimental representations; retain official `text_raw` and original citation for display. Do not assume the portal supplies parallel official translations. Any later experiment treating facts-to-rule abstraction as causal needs its own controlled intervention; current register-null findings only motivate that hypothesis.

### 7.4 Metrics and uncertainty

Predeclare **provision nDCG@10** as the primary multi-relevance ranking metric, with **Hit@5/10, true Recall@10, MRR@10**, Act hit/recall, and a right-Act/wrong-provision category. Add complete-support coverage for questions needing several provisions. Report language, source, domain, length, and risk slices with denominators; small slices are descriptive.

Retain per-query predictions and ranks. Use paired confidence intervals and resampling that respects article/provision clusters where questions are dependent, reporting the number and size of clusters. The existing query bootstrap is a useful legacy result, but a large provision-sharing component can make its independence assumption optimistic. With very few independent clusters, report that limitation rather than presenting a narrow interval as certainty. Predeclare a small primary comparison set; mark the many historical comparisons exploratory and account for multiplicity when asserting families of effects.

Three seeds describe training instability; query uncertainty describes evaluation sampling. Report both rather than using one as a substitute for the other. A sample of 200 independent binary outcomes has roughly ±7 percentage-point uncertainty near 50% before clustering; hundreds of labels do not guarantee detection of a one- or two-point gain. Size the final confirmation effort around the practical effect worth detecting.

### 7.5 Abstention and application evidence

Evaluate answerability and correctness separately. AUROC for answerability is not the same as top-result precision or legal safety. Try at most one simple dev-calibrated alternative, such as score margin or a lightweight answerability model, and report risk–coverage and false-confident retrieval rates on held-out answerable/unanswerable questions. If it remains weak, publish that limitation; do not delay the benchmark paper indefinitely trying to create a safety classifier.

Document the demo's `show_all` behavior: low-confidence results can still be displayed. Preserve the visible disclaimer, source links, snapshot date, raw text, and risk framing. A referral banner does not establish clinical or legal reliability. Measure end-to-end p50/p95 latency, peak memory, cold-start time, and model/index footprint on named hardware if efficiency is claimed. No web redesign is required for publication.

## 8. Shared-task strategy

The detailed factual reference is [official requirements](blp-2027-official-requirements.md). Plans below are recommendations, not organizer mandates.

The speech datathon's indexed official announcement gives **1 December for team changes, 15 December for registration, and 17 January for final uploads, at 23:59 Bangladesh time**. Its site could not be accessed directly during this research, so reconfirm these first. Task 1 systems are due 24 January (AoE); Task 2 systems are due 31 January, with its timezone unresolved. See the linked requirements investigation for the separate registration dates and primary sources.

| Task | Relationship to Dhara | Minimal credible entry | Recommendation |
|---|---|---|---|
| Task 1, BanglaKnight | Reuses text classification experience; new safety labels and written varieties | Character n-gram linear classifier, then one multilingual encoder; script/romanization consistency analysis | Good alternative if classification ownership is available; keep safety taxonomy separate from legal risk tiers |
| Task 2, multilingual cultural QA | Reuses Bangla data handling, LoRA, evaluation discipline; needs answer generation beyond Dhara retrieval | Start with 2A Bangla only, reproduce official baseline/scorer, compare one constrained adaptation | Best conceptual transfer, but a separate project and paper |
| Task 3, speech datathon | Almost no existing speech stack; involves people, regional recording and ASR errors | Follow official contributor guide, obtain consent, collect valid regional samples and analyze fixed ASR failures | Participate only with a dedicated speech/data owner; earliest administration window |

Task 2's 2A monolingual setting and 2B jointly trained multilingual setting are different participation choices. Selecting only a 2B Bangla leaderboard does not remove the multilingual training requirement. Follow official definitions for training-language restrictions and use of public external resources. A Bangladesh statute index alone does not cover everyday cultural QA across regions; a retrieval experiment would need permitted task-relevant knowledge. Do not transplant Dhara qrels as task answers.

For Task 2, use a separate directory/branch and official preparation/checker/scorer tools. Freeze question IDs, splits, language tags, response language, output completeness, generation parameters, tokenizer versions, and model identifiers. First establish exact local scorer reproduction, then compare the organizer baseline with one LoRA run. Only add retrieved context if allowed and a dev experiment shows value. Record that lexical/semantic answer matching does not fully measure factual accuracy; manually inspect errors without changing the official ranking metric.

For Task 1, split triplet/semantic families together for local validation so alternate scripts of the same prompt do not leak across folds. Compare raw text with any reversible normalization, report class-level performance and cross-form consistency, and verify the official submission-ID order. Legal descriptions of crime or abuse can be legitimate help-seeking; do not convert the task classifier into an automatic Dhara rejection gate without a separate application evaluation.

For Task 3, recruitment, consent, recording quality, transcription conventions, dialect labels, permitted storage, and withdrawal procedures precede ASR experiments. Do not repurpose private citizen legal questions as speech prompts. Do not infer dataset redistribution permission from a donation form or a web interface.

Suggested allocation if the active team is two people: 75–85% of available effort on Dhara and 15–25% on one shared task until 11 January, then finish frozen task predictions while the other person writes the Dhara paper. These are planning caps; choose based on actual availability. Separate results, splits, model cards, and paper claims. Shared-task participation is not a prerequisite for a regular Dhara submission, and leaderboard participation does not guarantee paper acceptance.

## 9. Dated delivery plan

| Window | Dhara deliverable | Shared-task work | Exit gate |
|---|---|---|---|
| **18–25 Nov** | Claims sheet, truthful result inventory, novelty matrix, expert invitation, annotation pilot design | Inspect all tasks; confirm live platforms/rules; create required author accounts | Named annotation/evaluation owners and one preferred task |
| **26 Nov–6 Dec** | Blind 30–50-item pilot; corpus QA sample; fresh question sourcing; fixed protocol | Register selected task early; if considering speech, check its December administrative deadlines immediately | Expert access and credible labeling protocol; else narrow paper scope |
| **7–20 Dec** | Re-adjudicate flagged legacy rows; annotate fresh set; freeze development corpus/method protocol | Reproduce official task baseline and format checker | Release/provenance inconsistencies enumerated; task pipeline runs |
| **21 Dec–3 Jan** | Complete expert adjudication and seal final labels; run main development comparisons and three-seed training | One bounded improvement over task baseline | Annotated confirmation set sealed; model search stays on dev |
| **4–10 Jan** | Act/provision ablation, human register pilot, language intervention, error taxonomy | Dev-only selection; prepare frozen inference and submission script | Decide full vs short paper and stop adding methods |
| **11–17 Jan** | Freeze Dhara models, hypotheses, thresholds, and comparison list | Task 3 upload deadline is reported as 17 Jan; Task 1 registration also 17 Jan | Official platform/timezone rechecked; prediction files validated |
| **18–24 Jan** | One final Dhara confirmation evaluation; generate tables and figures | Task 1 test submission by 24 Jan; Task 2 registration reported by 24 Jan | Test outcomes logged without retuning |
| **25–31 Jan** | Full manuscript draft, limitations, reproducibility package | Task 2 evaluation ends 31 Jan per current schedule | Selected task submitted; Dhara complete draft exists |
| **1–7 Feb** | Two independent manuscript reviews, numerical traceability, anonymous reproduction | Task system-paper draft from frozen experiment log | No unsupported headline or data-release claims |
| **8–12 Feb** | PDF/format/anonymity review; submission files ready and uploaded if portal permits | Finalize separate four-page system description if warranted | Internal submission deadline: 12 Feb |
| **13–15 Feb** | Submission buffer; verify receipt and final metadata | Verify separate task-paper receipt | Official deadline met |
| **26 Mar–16 Apr** | If accepted: respond to reviews, final metadata/artifacts, registration/presentation arrangements | Camera-ready task paper if accepted | Camera-ready and obligations confirmed |

The shared-task dates in this table have different source confidence and timezone rules. Task 2's platform URLs conflict; Task 3's direct site access was unavailable and dates were recoverable through indexed official content. Follow the companion report's verification notes. Treat 17 January as an operational warning, not permission to wait until that day.

Recommended ownership, to assign between actual members rather than assuming old four-person roles: one person leads annotation/provenance and writing; one leads evaluation/reproducibility and models; the legal collaborator reviews labels; both review claims and the final submission. A dedicated third owner is needed before committing to another shared task. Preserve actual contributors' credits and obtain their consent for the final author/contributor statement.

### Capacity and compute assumptions

Plan against available hours before promising the expanded dataset. Two people contributing 12–18 hours each per week over thirteen weeks provide roughly 312–468 person-hours; these are planning assumptions, not measured team capacity. Reserve about 80–180 person-hours for sourcing, independent annotation, legacy triage and adjudication, then replace that estimate with the pilot's actual minutes per row. For example, 200 cases at 6–12 minutes per annotator take 40–80 person-hours for two independent passes, before expert adjudication. Legal complexity can make this slower.

Reserve an additional 15–30 expert hours as an initial discussion range, depending on whether the expert reviews every fresh label or only adjudications and a stratified sample. Report the actual coverage; a sample review must not be described as full expert verification. If that support is unavailable, reduce data volume or claims rather than substituting AI for independent review.

Keep a bounded compute queue: existing cached baselines, one new embedding index, one translation control, one fixed-shortlist reranker, and three seeds of one training configuration. Measure GPU time and peak memory on a small pilot before reserving the full queue; hardware availability and training cost were not benchmarked in this research. Reuse cached document vectors where the model/template is unchanged, and rebuild whenever either changes. Do not upload sensitive questions to a paid API merely to save GPU time. A shared-task entry needs its own explicit time allocation and model/data permission check.

## 10. Release and paper package

The minimum paper package is a versioned corpus manifest, shareable question release, qrels, split IDs, annotation guide and agreement report, model/config manifests, per-query predictions, table-generation commands, environment lock, and limitations/data statements. Include hashes of corpus, qrels, splits, prompt templates and model revisions in every experiment manifest. Pin package versions from a working environment; do not claim that the current broadly ranged requirements reproduce every model.

Separate code licensing from source-text and dataset rights. BLAD's paper declares CC BY-SA 4.0; audit attribution and derivative obligations for the exact downloaded artifact and any portal additions. Newspaper paraphrasing and PII removal are useful controls, not a legal conclusion that redistribution is automatically permitted. Have the release-rights position reviewed, and use IDs, citations, acquisition instructions, or a restricted release if full text cannot be shared. Do not relabel restricted source content with a permissive software license.

Human-review all released questions for names, locations, workplaces, rare identifying facts, and combination risks, including the 388 rows marked `pii_removed=no`. Give that field an explicit meaning: checked and no PII found versus not reviewed. Generate `questions_release_v3` or another new version from validated annotations; never overwrite v2. Check qid coverage, language, domain, answerability, citation resolution, provenance, paraphrase status, and absence of verbatim/private fields. Do not upload data/models until that release check is complete.

For anonymous review, prepare a neutral artifact bundle without names, identifying repository links, git history, host paths, screenshots with identities, or identifying model-card fields. Keep full provenance privately; anonymization must not fabricate annotator independence. Confirm allowable artifact links with final venue instructions. The existing public project may be discoverable; do not promise perfect anonymity or delete history to simulate it.

An eight-page working allocation, to adjust after final page-count clarification:

| Content | Approximate pages |
|---|---:|
| Motivation, task and contributions | 0.75 |
| Related work | 0.75 |
| Corpus, query collection, annotation and rights | 1.75 |
| Protocol, baselines and metrics | 1.25 |
| Main results and Act/provision analysis | 1.50 |
| Language/register and errors | 1.00 |
| Limitations, responsible use and conclusion | 1.00 |

Core exhibits: dataset/annotation table; a same-population main results table; Act-versus-provision trade-off; language slices with denominators and CIs; and the abstention failure or error taxonomy. An architecture sketch is useful if space permits. Embedding projections do not prove the mechanism and are lower priority than controlled measurements.

Every quantitative manuscript claim should map to a run JSON, population, metric definition, comparison, and uncertainty statement. Avoid hand-typed tables maintained independently of CSVs. Do not include unrelated classifier/tagger syllabus coverage merely because it exists.

## 11. Work queue and stop rules

| ID | Priority | Action | Done means |
|---|---|---|---|
| D01 | P0 | Claims and provenance inventory | Every headline linked to evidence; historical/exploratory results identified |
| D02 | P0 | Independent annotation pilot and expert access | Actual identities/exposure logged; agreement reported before adjudication |
| D03 | P0 | Fresh confirmation-set protocol | Sources, grouping, supervision exclusions and custodian fixed before scores |
| D04 | P0 | Repair release metadata in a new version | Zero unexplained qid/domain/qrel mismatches; privacy review complete |
| D05 | P0 | Baseline and metric parity | Same corpus/template where needed; Hit vs Recall labelled correctly |
| D06 | P1 | Three-seed granularity replication | Act/provision outcomes and uncertainty saved by scripts |
| D07 | P1 | Independent encoder and translation controls | Correct official usage; no gold-conditioned rewriting |
| D08 | P1 | Fixed-shortlist and hierarchical ablation | Predicted-Act inference; oracle conditions explicitly separated |
| D09 | P1 | Human register/language diagnostics | Semantic preservation and answer-cue checks recorded |
| D10 | P1 | Corpus/date/error audit | Counts, corrections, unresolved applicability limits documented |
| D11 | P1 | Anonymous reproduce-and-submit package | A teammate can regenerate the main table from manifests |
| S01 | P0 if participating | Confirm one task and platform | Live challenge, rules, license, deadline/timezone recorded |
| S02 | P1 | Official task baseline and one improvement | Local scorer/checker reproduce; frozen test predictions accepted |
| S03 | P1 | Separate system paper | Distinct task-specific methods/results and submission receipt |

**By 6 December:** if no expert or credible independent annotation route exists, switch to a narrower methods/diagnostic paper and describe label limitations; do not advertise a high-confidence legal gold standard.

**By 10 January:** stop method additions. Choose full versus short on evidence, not ambition. A confirmed negative result and a reusable benchmark can support a strong contribution; a positive model gain is not compulsory.

**If hierarchy or translation fails:** retain the measured diagnostic contribution. **If abstention fails:** report it. **If rights remain unresolved:** narrow the released materials and accurately state access limitations. **If task participation consumes the main paper's critical path:** freeze a baseline entry or drop the extra task rather than compressing annotation into a cosmetic check.

The immediate next step is D01–D03 and S01: fix what the paper will claim, secure independent legal validation, and select a manageable task. The project already has enough software to begin that work.

## 12. Verification limits

This report checks existing documents, targeted code and result artifacts, and official web sources. It does not independently certify label correctness, source rights, current law, benchmark reproducibility, or the reported bootstrap implementation. No tests, training jobs, submissions, registrations, uploads, or outreach were performed. Official schedules and task platforms must be rechecked before use.
