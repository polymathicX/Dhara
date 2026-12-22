# Related work and experimental design for BLP 2027

Research note, 22 December 2026. The literature and local results motivate the proposed experiments. The hypotheses below are untested.

## The research question

**How do linguistic register, query organization, and statute-identifying cues affect the recovery of Bangladesh statutory provisions from Bangla questions, and can question-only normalization improve retrieval for people who lack legal vocabulary?**

The intervention should make the retrieval system accommodate the user's ordinary language. The practical objective is evidence recovery with less demand on the user's legal knowledge. A controlled study of this kind can support a paper about Bangla NLP even if the best intervention produces a modest gain.

## What the existing evidence establishes

| Evaluation | Observation | Interpretation |
|---|---|---|
| Legacy 480, BGE-M3 + EmbeddingGemma 2 rank fusion | Hit@10 40.63%, Recall@10 29.41%. Qwen reranking lowers both. | Candidate coverage and ranking remain problems. [Analysis](../../results/runs/hybrid_rerank_analysis_v1.json) |
| Dev36, same encoder, question-only English translation | Original, translation and dual-language rank fusion each yield 38.89% Hit@10. English-target hits increase from 1/14 to 3/14. | Mixed-language retrieval matters, but translation alone has limited support here. [Diagnostic](../../results/runs/development_retrieval_diagnostic_v1.json) |
| Dev36, gold Act oracle | Direct retrieval yields 38.89% Hit@10 and 27.31% Recall@10. Gold Act restriction yields 80.56% and 61.11%. Predicted Act centroid expansion has no aggregate Hit@100 gain. | Correct Act identification creates considerable headroom under this oracle. [Diagnostic](../../results/runs/development_retrieval_diagnostic_v1.json) |
| External control, fixed BGE, 132 mapped question stems | Hit@10 78.03%, Hit@100 92.42%. Bangla 66.67%, English 89.39%. Gold Act Hit@10 93.94%. | The same system recovers many published references. The source-language groups contain different questions. [Baseline](../../results/runs/mahadi_control_baseline_v1.json) |
| Earlier 70-pair register pilot | No clear dense Hit@10 gain and 16 rewrites added Act/section markers. | Preserving register cues independently of citation cues is essential. [Claims ledger](blp-2027-claims.md) |

The external control is derived from machine-generated multiple-choice questions published by Mahadi et al. Their legally trained reviewers checked answer keys against supplied statutory provisions. Dhara maps the cited identifiers to its own collection and retrieves using stems alone. There are 95 unique mapped provisions, with 45 of the 132 items targeting a provision used as a positive during v6 training. The comparison with legacy citizen questions differs in provenance, legal coverage, gold-label construction and number of references. Even the same-Act and shared-provision subsets are small. Treat the gap as an exploratory observation. [Mapping](../../results/runs/mahadi_control_mapping_v1.json), [Matched subsets](../../results/runs/citation_control_comparison_v1.json), [Source paper](https://aclanthology.org/2026.nllp-1.24/).

## Closest primary research

| Study | Relevant prior contribution and boundary for Dhara |
|---|---|
| [Reza et al., NORA 2026, Beyond Chunking](https://aclanthology.org/2026.nora-1.8.pdf), §§3, 6 and Appendices B, C, E | The legal benchmark comprises 1,100 Bangla queries and 735 Acts. Queries explicitly identify Act names, and title-only retrieval reaches 100% Recall@10. The tuned field weights were selected on the full benchmark. This is a particularly relevant example of information supplied by the question affecting the difficulty of a retrieval task. Dhara can examine provision recovery from questions lacking identifiers and distinguish the benefit of an Act-name cue from the benefit of filtering candidates to the Act. |
| [Mahadi et al., NLLP 2026, Do Small Models Use the Law You Give Them?](https://aclanthology.org/2026.nllp-1.24/) | Bilingual Bangladesh legal QA with supplied-law controls, retrieval and scoring effects. LoRA gains in measured QA accuracy do not establish stronger reliance on the governing provision. Use their source-linked controls for a different open-retrieval task and keep QA accuracy separate from provision recovery. |
| [Mina, 2025 preprint](https://arxiv.org/html/2511.08605v2), retrieval architecture | A Bangladesh legal assistant already retrieves relevant Acts using summaries and then retrieves sections. A hierarchical Act-to-provision system alone supplies little novelty. Dhara can evaluate routing as an intervention, with an explicit candidate-budget control and error decomposition. |
| [BaLeQA, December 2026 preprint](https://arxiv.org/abs/2612.25477) | A further Bangla legal QA benchmark covers multiple-choice and written questions. Avoid claiming to introduce the first Bangla legal benchmark. Check the actual availability and release terms before any reuse. |
| [STARD, Findings of EMNLP 2024](https://aclanthology.org/2024.findings-emnlp.625.pdf), §3 and §4 | Annotation for Chinese real-consultation statute retrieval separates recall, legal-fact decomposition and filtering. The task uses real scenarios and legally informed labels. This is important prior work on mapping lay descriptions to legal concepts and on expert annotation. |
| [Lotfi et al., bBSARD, 2024/RegNLP 2025](https://arxiv.org/html/2412.07462), §3.2 and Appendix B | The Dutch extension of French statutory retrieval uses parallel legislation and translated questions. Its translation prompt supplies the relevant law as context. Dhara's experimental transformations should use question text alone, to prevent reference-specific terminology entering the intervention from a gold article. |
| [Hagen et al., Findings of EMNLP 2024](https://aclanthology.org/2024.findings-emnlp.248/) and [Jang et al., EMNLP 2026](https://aclanthology.org/2026.emnlp-main.2156/) | Robustness to wording and surface changes is an established IR research direction. Jang et al. evaluate adaptive RAG under semantically equivalent query variants. Dhara's distinction should be controlled legal-register and citation-cue experiments in Bangla and tracing failures to statutory retrieval stages. |
| [Lee et al., Decompose-and-Refine, May 2026 preprint](https://arxiv.org/abs/2605.24454) and [Karimi et al., CLAREX, December 2026 preprint](https://arxiv.org/abs/2612.25402) | Korean statute-grounded QA uses issue decomposition and statute-aligned query generation. Persian legal retrieval uses terminology expansion and several reformulation views. These preprints further limit claims of new reformulation or decomposition architectures. |
| [Ahmadi et al., LEMUR, EACL SRW 2026](https://aclanthology.org/2026.eacl-srw.18/) | Multilingual legal-domain contrastive training improves retrieval on its European legislation task. Domain supervision merits a controlled test if Dhara obtains trustworthy matched examples, but transfer to citizen-oriented Bangladesh provisions remains an empirical question. |
| [Kawada et al., NLLP 2026](https://aclanthology.org/2026.nllp-1.22/) | Multiple required evidence items make partial recall insufficient to characterize retrieval. Report the proportion of questions with all designated provisions retrieved, alongside Hit@k and Recall@k. |

The defensible research contribution is a paired Bangla statutory reference recovery evaluation, with distinct tests of wording, language, and statute-identity cues, plus a targeted intervention based on the observed failure stages. Establishing its exact novelty still requires comparing the final protocol with these papers. The proposed design does not promise a particular score or workshop acceptance.

### Additional evidence of an active research area

The 22 December follow-up search covered Bangla/Bengali legal retrieval and citizen queries, legal term and register sensitivity, paraphrase robustness, and cross-lingual domain-specific retrieval, using ACL Anthology, arXiv and publisher searches. The following studies help establish the research context and further constrain the novelty claim.

| Source | Relevance |
|---|---|
| [Mandiga et al., UncertaiNLP 2026](https://aclanthology.org/2026.uncertainlp-main.34/) | Reports retrieval instability under meaning-preserving paraphrases across five dense encoders on general QA datasets. A more specific study of the cues that explain this phenomenon in Bangla statutory retrieval has a clear connection to current NLP research. |
| [The Cross-Lingual Cost, ArabicNLP 2025](https://aclanthology.org/2025.arabicnlp-main.6/) | Investigates retrieval biases when queries and domain-specific documents have different languages in Arabic/English collections. Dhara should measure target-language interactions with paired query variants and a fixed corpus. |
| [Kabir et al., LegalRAG, 2025](https://arxiv.org/abs/2504.16121) | Bilingual QA and refined retrieval over Bangladesh Police Gazettes already exist. The proposed study needs evidence about the user's linguistic input and exact statutory reference recovery beyond another pipeline improvement. |
| [BanglaShadhu, QPAIN 2026](https://ieeexplore.ieee.org/abstract/document/11546481) | Studies representation of Sadhu and Cholit registers in Bengali classification. Specialist legal terminology versus everyday language is a distinct research variable with different downstream outcomes. |
| [Stammbach et al., Legal Retrieval for Public Defenders, 2026 preprint](https://arxiv.org/abs/2601.14348) | Studies realistic legal-search behavior and transfer of retrieval benchmarks to practitioners' needs. Dhara can similarly assess ecological validity through source-reviewed citizen questions, within a narrower statutory task. |
| [HiiL justice needs survey, 2018](https://dashboard.hiil.org/data-by-country/bangladesh-justice-needs-2018/) | The historical survey of 6,000 Bangladeshi adults provides independent evidence that everyday legal problems and information or advice seeking are substantive social concerns. It does not measure the benefit of a retrieval system. |

Within the searched literature, the specific combination of controlled query organization, legal vocabulary and language manipulations with the same designated provision in a Bangla citizen-oriented retrieval setting remains a plausible research gap. This was a focused literature review rather than a systematic search of every publication. The team should revisit the closest experimental protocols at its January 4 decision gate and again before manuscript freeze.

## Three hypotheses and how to test them

### H1. Everyday wording changes reference recoverability

Select self-contained external control stems before inspecting item-level retrieval outcomes. Some multiple-choice stems need their answer options to convey the legal issue. Record their exclusion and reasons. Keep a sufficiently sized, separately reviewed citizen-question cohort for testing transfer.

For each eligible question, prepare parallel variants of the same underlying facts and request. If the budget permits four cells, cross Bangla/English with everyday/formal wording. A smaller primary experiment can use three versions in Bangla (original, everyday, formal) and a faithful English version as a secondary language comparison. Use equal reference IDs, the same law snapshot, encoder, corpus, candidate budgets and output metric. Create the variants from the question alone. Preserve any original citation cues consistently, and stratify questions containing such cues.

Have bilingual reviewers verify that every version preserves actors, facts, remedy or question intent, modality, exceptions, negation, dates and quantities. An appropriately trained legal reviewer should check a subset for changes in legal meaning and adjudicate doubtful examples. Freeze the evaluation set after review, without consulting scores. Report rejection counts and unresolved items. Language and register differences measured on the same underlying item support substantially clearer inference than a comparison of independent English and Bangla questions.

### H2. The benefit comes from identifiable cues rather than formality as a whole

Define these distinct transformations and controls in advance.

| Intervention | What changes | Control |
|---|---|---|
| Format | Everyday question rewritten as explicit fact and requested-issue slots | Preserve vocabulary and facts as closely as possible, use the same original facts and issue, audit lengths and token counts. |
| Legal terminology | Question-only reformulation into more precise vocabulary | Fix facts, intent, language and presentation format. Prohibit insertion of statute titles, section numbers, or answer information unavailable in the original. |
| Language | Faithful translation into English | Hold query register and legal facts constant, record document language separately. |
| Act identity | Add a known Act name in a separate oracle diagnostic, or mask naturally present Act names | Record these as cue-access conditions. Compare textual Act cue with hard restriction to gold Acts. Retain separate metrics for feasible predicted Act routing. |

Do not add the target section number to the main experiment. Revealing this identifier makes the recovery task trivial. Questions with deliberately removed decisive legal facts may become under-specified and cannot inherit their previous labels without review.

Measure spelling/script normalization, tokenization, query length, code-mixing, explicit citation cues, legal terminology, lexical overlap with reference text and document language as explanatory features. Feature associations describe the evaluation population. Paired interventions with semantic equivalence support stronger claims about manipulations of the question text. Standard colloquial Bangla and authenticated regional dialects require different evaluation protocols. Do not claim dialect coverage from generated rewrites.

### H3. A small question-only intervention can correct a specific retrieval failure

Keep BM25, cached BGE-M3 and a documented dense or hybrid control. Compare original query retrieval, rewritten query retrieval and fusion of the two views at matched retrieval budgets. If H1–H2 identify Act discovery as an important bottleneck, test predicted Act routing with a fixed number of candidates and a direct fallback. Assess Act coverage, the presence of each designated provision in the candidate set, final provision ranking, and recall/completeness after reranking. Count wrong-Act failures, missing within-Act candidates and ranking failures separately.

Only consider contrastive adaptation if the analysis identifies a failure that training is positioned to address. Use faithful matched question variants and evidence-backed reference targets from the training partition, check same-Act negatives for relevance, and exclude held-out question groups and target-provision groups from the new training examples. Keep comparison seeds and budgets consistent. Audit any target exposure inherited from existing training data. Freezing all variables except question representation is informative even with pretrained models. The location of a model's developer is a poor basis for predicting Bangla quality. The relevant evidence is its measured performance on matched Bangla and English inputs.

## Statistical and validity checks

- Prespecify a primary endpoint and test contrast. Use provision-level Recall@10 and Hit@10 with deduplication, plus candidate recall at a larger fixed budget, MRR or nDCG, and all-reference completeness for multi-reference queries. For single-designated-reference questions, 100% Hit@10 still yields only 10% Precision@10 with ten results and binary relevance limited to that reference. Report the label scope and avoid converting Hit into accuracy.
- All versions of a question belong in the same cohort. Estimate paired differences and dependence-aware confidence intervals by original item or target-provision groups, with absolute hit counts and paired wins/losses. Do not treat generated variants as independent observations. With only 132 mapped items and 95 different provisions before exclusions, interaction estimates can be noisy. Use predeclared primary comparisons and treat smaller slices as exploratory.
- Keep the external mapped set as an already-explored source-specific control. For confirmatory evaluation, freeze new held-out item groups before inspecting model results, document prior exposure and report sensitivity to previously seen positive provisions. A query split addresses question overlap, whereas a provision split addresses target exposure.
- The published answer-key citation supports known-reference recovery. Additional relevant provisions may exist, and the original legal snapshot may differ from today's legislation. Check mapped text and version provenance. Keep label completeness, applicability and answerability claims within the scope of review. AI-generated proposals are useful for drafting and formatting, with human review needed for semantic equivalence and qualified review for legal applicability.

## Skeptical reviewer check

| Likely review objection | Required evidence |
|---|---|
| Higher external results simply reflect questions derived from law text. | Paired variants of the same item, question-only transformations, unchanged target, controlled identity cues, and a separately reviewed citizen cohort. |
| The reformulation introduces clues or changes the legal meaning. | Archived inputs and prompt, reviewer decisions blind to scores, rejection rules, preservation audit and separate cue oracle. |
| The method is already in Mina, STARD, CLAREX or other retrieval studies. | Controlled cue-level ablations, provision-granularity evaluation, fixed candidate cost and stage-specific error analysis that demonstrate the new empirical finding. |
| The improvement is overfit or contaminated. | Frozen protocol, question and target exposure accounting, matched comparison on new evaluation data, and uncertainty estimates. |
| Better retrieval proves better legal help. | Claim retrieval of designated evidence at the tested granularity. Preserve original questions and law provenance, and evaluate any user-facing or legal-answer claim separately. |

Choose an intervention only after reviewing the controlled results. A well-supported finding of limited benefit from formalization, translation or predicted routing can be more informative than an uncontrolled increase in a benchmark score.
