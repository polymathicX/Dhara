# Dhara BLP 2027: claim and evidence sheet

Drafted 15 December 2026. Use this sheet to control manuscript scope. Existing observations are from legacy artifacts; new validation has not been completed. The current execution protocol is the [three-person team plan](BLP_2027_TEAM_PLAN.md), with the [related-work review](BLP_2027_RELATED_WORK_AND_DESIGN.md).

**22 December update.** The [revised direction](BLP_2027_SUBMISSION_ROADMAP.md#direction-update--22-december-2026) prioritizes a controlled study of recovery of cited statutory provisions across question language and register, with Act routing as the intervention. The new development-only oracle gold-Act diagnostic is strong evidence of conditional headroom (Hit@10 80.56%, direct BGE 38.89%), whereas predicted centroid expansion did not improve overall candidate coverage and English translation alone did not improve aggregate Hit@10. A separately sourced, 132-item mapped citation-control baseline attained 78.03% Hit@10. Those items were generated and reviewed in the published [NLLP study](https://aclanthology.org/2026.nllp-1.24/); they are different from Dhara's diverse citizen questions, and cross-population score differences do not isolate a causal register or language effect. No new expert adjudication of Dhara citizen labels has been completed. The remaining claim table is a legacy claim register, with C7 now an open hypothesis supported by the oracle diagnostic only.

## Paper question

Given the same legal facts, request and designated reference, which changes in Bangla wording, question organization, legal terminology and query language affect provision retrieval? Can a question-only adaptation reduce a measured failure stage without requiring users to know the legal identifiers?

Working title — **From Everyday Bangla to Legal Statutes: Which Query Cues Matter for Provision Retrieval?**

## Claim–evidence map

| ID | Candidate manuscript statement | Existing evidence | Status / requirement before use |
|---|---|---|---|
| C1 | We construct a provision retrieval benchmark from an enriched Bangladeshi statutory collection and citizen-question annotations. | [Corpus statistics](../../results/tables/corpus_stats.csv): 39,484 chunks, 35,938 provisions, 1,227 Acts. [Gold audit](../../results/runs/gold_audits_v1.json): 480 answerable and 72 unanswerable rows. | Artifacts exist. Benchmark-quality claim needs independent validation, a reproducible release, upstream attribution and rights review. Do not call all annotations independently expert-verified. |
| C2 | Retrieval effectiveness differs substantially by gold-provision language in this collection. | [Unified benchmark](../../results/tables/unified_benchmark_v1.csv) reports English/Bangla/mixed slices with 301/98/81 answerable questions. | Supported as a legacy descriptive observation. Recheck reviewed labels, independent baseline and confirmation set. Does not establish a causal language effect or population-wide prevalence. |
| C3 | Synthetic-only adaptation improves identifying a relevant Act but can damage exact-provision ranking. | [Existing paired comparisons](../../results/tables/unified_benchmark_v1_compare.csv): attempt4 vs acttitle on all480 gives Act Hit@10 +0.1146, CI [0.0750, 0.1542]; provision Hit@1 −0.0500, CI [−0.0792, −0.0187]; nDCG@10 −0.0354, CI [−0.0574, −0.0137]. | Exploratory legacy evidence, single training seed and query bootstrap. Need three-seed replication, exposure accounting, dependence-aware uncertainty where feasible, and confirmation. Phrase the scope narrowly. |
| C4 | v6 materially improves provision retrieval over its matched zero-shot control. | Same comparison CSV: heldout72 Hit@10 +0.0139, CI [0.0000, 0.0417], one win and zero losses. | **Not established.** Do not use as a headline success claim. The 72 combine dev+test; they are not a new pristine test set. |
| C5 | A colloquial-to-formal register gap causes dense retrieval failures. | [Register pilot](../../results/runs/register_pair_probe_v1.json): LLM-written 70-pair experiment; no clear dense Hit@10 benefit; 16 rewrites add Act/section marker words. | **Not established.** Either collect a validated controlled experiment or retain register only as motivation and an exploratory diagnostic. |
| C6 | Cosine-threshold abstention makes Dhara safe for legal use. | [Existing answerability results](../../results/tables/unified_benchmark_v1_abstention.csv): AUROC about 0.55–0.57. | **Unsupported.** Report weak answerability discrimination and deployment limits. Retrieval accuracy, answerability and legal safety are different outcomes. |
| C8 | The same encoder finds English-only law from Bangla control stems far more often than from citizen questions, and the gap remains when document language, Act coverage, reference count and length are matched. | [Gap decomposition](../../results/runs/gap_decomposition_v1.json): 66.7% against 22.7% Hit@10 for one English-only reference, difference 44.0 points, CI [30.1, 57.6]. | Supported as a descriptive comparison of two different question sets. It rules explanations out and does not prove a cause. |
| C9 | A citizen's narrative helps retrieval. | [Question shape](../../results/runs/question_shape_pilot_v1.json): question sentences only, −12.2 points Hit@10, CI [−16.7, −7.9], n=403. | Exploratory. Removing sentences can remove legal facts, so do not call the versions equivalent. |
| C10 | Naming the specific legal issue helps about as much as naming the Act. | [Cue ladder](../../results/runs/oracle_cue_ladder_v1.json): section heading +50.6 points Hit@10, CI [40.4, 60.7]. Act title +52.8. Wrong Act −7.9. n=89. | **Oracle upper bound only.** Headings are part of the indexed text. The reviewed C1/C3 comparison is required before making this claim. |
| C11 | Citizen labels are accurate. | 15 of 25 labels share a section with the sections cited in the published reply, 20 of 25 share an Act. | **Not established.** Needs a human check of the citations and qualified legal review. |
| C7 | Hierarchical Act-to-provision retrieval improves the system. | No completed supporting experiment in this planning update. | Optional hypothesis. Requires predicted-Act inference, direct-retrieval controls and a clearly separated oracle upper bound. Do not prewrite a positive result. |

## Minimal manuscript outline

1. **Problem and task:** citizen scenarios to citable provisions; mixed-language targets; research questions.
2. **Related work:** distinguish upstream BLAD, citizen statutory retrieval such as BSARD, and Bangladesh legal QA/Act-level benchmarks.
3. **Resource:** collection, snapshot date, chunk/provision distinction, question provenance, annotation independence, reliability and release rights.
4. **Protocol and methods:** training exposure, legacy versus confirmation data, model-specific input conventions, paired evaluation, multi-relevance metrics.
5. **Results and analysis:** same-population baselines, language slices, Act/provision trade-off, seeds, errors and uncertainty.
6. **Limitations and responsible release:** label uncertainty, sampling, applicable law date, repeated legacy-set use, weak abstention and no demonstrated access-to-justice impact.

## Writing rules for this paper

- Say **Hit@k** for any-relevant-provision success; reserve **Recall@k** for the fraction of relevant provisions retrieved.
- Keep chunk count separate from provision count, and shareable benchmark material separate from private source text.
- The sample's English-target share describes the collected questions; it does not estimate all citizens' legal needs.
- Distinguish human-question-unseen, provision-unseen and Act-unseen evaluation; synthetic-only training does not automatically make a question's positive provision unseen.
- Label old results exploratory and new controlled checks confirmatory only when their collection and custody justify that term.
- Every abstract result must have a run ID, population, metric, comparison and uncertainty statement before final submission.

## Review before the abstract is finalized

| Dimension | Current unresolved question |
|---|---|
| Contribution | Does the reviewed resource and replicated diagnostic add enough beyond existing Bangla legal resources? |
| Clarity | Can a reader distinguish retrieving an Act from retrieving the provision that supports an answer? |
| Experimental strength | Do matched controls, another encoder and seed runs sustain C2/C3? |
| Evaluation completeness | Are annotation independence, multi-provision relevance, train exposure and confirmation custody documented? |
| Method soundness | Are retrieval templates, truncation, provision deduplication and uncertainty handled consistently? |

Current disposition: resolve these through annotation, controlled experiments and scope reduction. They are not solved by the existence of this document. No paper abstract, final result or benchmark release is certified by this sheet.
