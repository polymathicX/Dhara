# Dhara research plan for BLP 2027

**22 December 2026 · Team of three · Target submission 12 February 2027**

Sarwad, Sorup and Sifat will develop a reproducible empirical study of how the wording of everyday Bangla questions affects the recovery of statutory provisions. This is the team's proposed research protocol and work allocation. The [earlier roadmap](BLP_2027_SUBMISSION_ROADMAP.md) documents the project's evolution. Use this plan for current priorities and deadlines, the [claim register](blp-2027-claims.md) for allowable conclusions, and the [related-work review](BLP_2027_RELATED_WORK_AND_DESIGN.md) for the literature and experimental rationale.

## 1. The research question and its value

**Working title** — *From Everyday Bangla to Legal Statutes: Which Query Cues Matter for Provision Retrieval?*

**Research question** — Given the same legal facts, request and designated reference, how do changes in Bangla wording, question organization, legal terminology and query language affect the retrieval of the relevant provision? Can a system adapt a citizen's original question to recover that evidence without requiring the citizen to know statutory identifiers or specialist vocabulary?

Citizens can express a legal problem through an ordinary description of events, relationships and desired outcomes. Statutes use specialized terms and may be written in English. A search engine should be able to bridge this mismatch. Research on the underlying linguistic and information-retrieval problem can inform search for other official Bengali and bilingual documents as well. For Dhara, the outcome under study is recovery of designated statutory evidence. Any claim about citizens' understanding, legal advice or access-to-justice outcomes would require an additional evaluation.

There is an independent practical motivation. HiiL's 2017 survey of 6,000 randomly selected Bangladeshi adults, published in 2018, found substantial everyday legal needs and that only around half sought information or advice. The survey is historical and does not measure search technology or language effects. It grounds the relevance of studying citizen-oriented information retrieval. [HiiL justice needs survey](https://dashboard.hiil.org/data-by-country/bangladesh-justice-needs-2018/)

### Is this a research gap?

The literature review identifies a credible, narrow gap to investigate, with an important novelty check before committing to a manuscript. Query reformulation, legal retrieval, Bangla legal QA and Act-to-section retrieval already have substantial prior art.

| Closest research | What remains to investigate in Dhara |
|---|---|
| Reza et al., NORA 2026, report 100% Act-level Recall@10 for a Bengali evaluation whose questions explicitly name Acts. | Provision retrieval where Act names and section numbers are unavailable. Measure the effect of revealing or withholding an Act cue and the separate effect of changing language or wording. [Paper](https://aclanthology.org/2026.nora-1.8/) |
| Mahadi et al., NLLP 2026, investigate Bangladesh legal QA with supplied-law controls. Mina and BaLeQA address Bangladesh legal assistance and QA. | Hold a cited provision fixed and perturb the question itself. Study open retrieval over the same corpus, including the mixed Bangla/English document-language problem. [Mahadi et al.](https://aclanthology.org/2026.nllp-1.24/), [Mina](https://arxiv.org/abs/2511.08605), [BaLeQA](https://arxiv.org/abs/2612.25477) |
| Kabir et al. study bilingual retrieval and question answering on Bangladesh Police Gazettes, including query refinement. | Measure independently controlled everyday/legal wording and format against fixed provision references, with stage-specific retrieval outcomes. [LegalRAG](https://arxiv.org/abs/2504.16121) |
| STARD studies consultation-to-statute retrieval in Chinese, bBSARD extends French retrieval to Dutch, and CLAREX studies Persian legal query reformulation. | Test individually controlled Bengali linguistic cues and their interaction with the language of the designated provision. Analyze candidate discovery and provision ranking at the same retrieval budget. [STARD](https://aclanthology.org/2024.findings-emnlp.625/), [bBSARD](https://arxiv.org/abs/2412.07462), [CLAREX](https://arxiv.org/abs/2612.25402) |
| BanglaShadhu studies Bengali literary/common register classification. | Examine register-related changes in downstream retrieval using equivalent legal intents. Everyday-to-specialist legal wording is a different distinction from the historical Sadhu/Cholit distinction. [BanglaShadhu](https://ieeexplore.ieee.org/abstract/document/11546481) |
| Mandiga et al., UncertaiNLP 2026, study paraphrase-induced retrieval instability across multiple dense models. ArabicNLP 2025 reports a cross-lingual retrieval cost over Arabic/English documents. | Investigate which specific linguistic changes explain instability and cross-language errors in the Bangla statutory setting. Robust multilingual retrieval is already an active research area. [Paraphrase instability](https://aclanthology.org/2026.uncertainlp-main.34/), [Cross-lingual cost](https://aclanthology.org/2025.arabicnlp-main.6/) |
| Work on public-defender search shows the importance of realistic queries and domain-specific evaluation. | Test the transfer from supplied-law source questions to ordinary Bangla citizen-language questions, with a bounded source-reviewed citizen cohort. [Stammbach et al.](https://arxiv.org/abs/2601.14348) |

The reviewed literature has not established the combined controlled cue and reference-recovery experiment for Bangla described here. This is a scoped literature finding, subject to further checking. Sarwad will maintain a table of closest papers, their task, input assumptions, supervision, output granularity and intervention. Before 4 January all three must be able to identify a specific new empirical result the proposed experiment can establish. A different model, an extra pipeline stage, or translating an existing benchmark by itself is insufficient for the intended contribution.

### Hypotheses to test

- **H1, question organization and terminology.** Given identical facts and request, presentation and lexical register may change which provisions the retriever ranks. Test these independently. A legal term might help identify an issue, while rearranging identical words might have little effect. Either outcome is informative.
- **H2, cross-lingual retrieval.** Faithful Bangla/English pairs may exhibit different retrieval behavior depending on the designated provision's language. Measure the interaction using the same items and reference IDs. Distinguish language from question type, target language and explicit legal clues.
- **H3, adaptation.** A faithful query adapter or candidate-aware Act router can reduce a measured failure mode with fixed candidate budgets. Select one intervention on development data, quantify its actual benefit, and assess whether it transfers to source-reviewed citizen questions.

The paper should deliver a valid paired evaluation with clear inclusion criteria, results that explain a linguistic or retrieval-stage failure, and an intervention or a substantive controlled negative finding. A positive model gain remains a hypothesis. BLP acceptance depends on the resulting contribution, evidence and review.

## 2. What the measurements already tell us

The current experiments motivate the study and determine where to spend resources. The relevant runs use the frozen corpus of 39,484 chunks, 35,938 provisions and 1,227 Acts. The legacy pool has 480 answerable and 72 unanswerable items. Within the answerable pool, 301 have English-only designated targets, 98 Bangla-only and 81 mixed. These are sample characteristics. [Corpus statistics](../../results/tables/corpus_stats.csv), [Annotation audit](../../results/runs/gold_audits_v1.json)

| Existing experiment | Population and observed outcome | Implication for the plan |
|---|---|---|
| Zero-shot BGE-M3 with Act-title input | Legacy 480, Hit@10 35.42%, true Recall@10 24.97%. | Fix as the initial dense control. |
| EmbeddingGemma 2 | Legacy 480, Hit@10 32.71%. | Retain as a second encoder for generalization checks if compute permits. |
| BGE-M3 + EmbeddingGemma 2 RRF | Legacy 480, Hit@10 40.63%, true Recall@10 29.41%. | Fusion adds some coverage. |
| Qwen3-Reranker-0.6B on the fused shortlist | Legacy 480, Hit@10 37.08%. | Reranking consumed compute and reduced measured quality. |
| Candidate-coverage audit | At least one reference occurs in the two retrieved lists for 348/480 items. The final 50-provision shortlist covers 281/480. Oracle selection from that shortlist has true Recall@10 of 46.46%. | Improve finding the designated evidence before adding more reranking. |
| Gold-Act restriction | Legacy development 36, Hit@10 38.89% direct and 80.56% when the correct Acts are supplied. Translation and dual-query retrieval give no aggregate Hit@10 improvement. Naive centroid expansion gives no Hit@100 gain. | Act identification is worth diagnosing. Actual routing must discover Acts from the question. |
| External published control | 132 mapped stems with one designated section each. BGE achieves Hit@10 78.03% overall, 66.67% for 66 Bangla stems and 89.39% for 66 English stems. | The question populations differ substantially. Build paired controls to identify why. |

Sources — [Unified benchmark](../../results/tables/unified_benchmark_v1.csv), [Gemma comparison](../../results/runs/embeddinggemma2_paired_v1.json), [Hybrid reranking](../../results/runs/hybrid_rerank_analysis_v1.json), [Retrieval ceiling](../../results/runs/retrieval_ceiling_v1.json), [Development diagnostic](../../results/runs/development_retrieval_diagnostic_v1.json), [External baseline](../../results/runs/mahadi_control_baseline_v1.json).

The external stems were constructed from supplied law, and their answer keys were checked by legally trained reviewers. They are generally simpler, have single designated references, and differ from citizen questions in provenance, domain and labeling. The source Bangla and English groups contain different questions. An observed 78% versus 35% Hit@10 gap is promising motivation for paired experiments. It does not identify a causal effect of question structure or Bangla language proficiency.

The previous 70-pair register pilot is also exploratory because 16 rewrites added Act/section-marker words. A new experiment must prevent these additions in the primary conditions. [Register pilot](../../results/runs/register_pair_probe_v1.json)

**Compute decision.** Keep BGE-M3 and BM25 as controls. Reuse Gemma 2 for a limited replication. Qwen's measured reranking regression establishes a reason to defer another reranker. NVIDIA's Nemotron model documentation includes multilingual evaluation and Bengali, so model origin alone is insufficient evidence of Bangla capability. Test Nemotron only if a specific, development-supported ranking hypothesis and suitable GPU are available. [Embedding model](https://huggingface.co/nvidia/Nemotron-3-Embed-1B-BF16), [Reranker](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-BF16)

## 3. Build the evaluation that answers the question

### 3.1 Two complementary sources

**Source-controlled reference recovery.** Start with Mahadi et al.'s 150 supplied-law MCQs, using the pinned public source and citation mapping. There are 132 simple sections mapped to 95 distinct provisions, with 18 schedule items excluded. Select stems based on self-contained meaning and source validity, before variant retrieval results are inspected. Read only the question when drafting a reformulation. Some MCQ stems depend on answer options. Exclude them from the question-only cohort with a reason, or explicitly study a separate all-options condition without answer keys. Preserve source references and check the version of each mapped section against the corpus. [Mapping and exposure counts](../../results/runs/mahadi_control_mapping_v1.json), [Source paper](https://aclanthology.org/2026.nllp-1.24/)

**Citizen-question transfer.** Begin with a bounded sample of self-contained Dhara questions, ideally 30–60 new or source-reviewed cases across the domains actually supported. Prefer documented citations in the source response, an explicit legal issue and readable context. Review the whole relevant source privately. Several legacy questions are fragments or mention multiple legal issues. Record corrections as a new version with justification, and exclude unresolved questions from a known-reference evaluation. Keep multi-provision questions and missing-fact cases where their reference scope can be supported. Report the sampling criteria and resulting domain distribution. No claim of representative Bangladeshi citizen needs follows from convenience sampling.

**Development split.** [`scripts/90_split_blp_controls.py`](../../scripts/90_split_blp_controls.py) has created a score-independent proposed group assignment for the source-controlled items. Development has 44 stems (22 Bangla, 22 English) across 32 provisions. Future evaluation has 88 stems (44 Bangla, 44 English) across 63 provisions, with zero shared provision IDs. The previously run BGE baseline covers all original stems. The proposed assignment protects future variant preparation and method selection, and the original stems remain exploratory. Verify semantic near-duplicates and eligible items before finalizing the split. [Group assignment](../../results/runs/blp_control_group_split_v1.json)

For new citizen data, split by source case and the connected components of all designated provisions. Keep translations, reformulations, paraphrases and the original question in the same partition. Link source and citizen cohorts when they share a target or are semantic near-duplicates. Final method training excludes held-out component questions and designated provisions as supervised positives. The legacy v6 pool contains positive-provision exposure for 45 of the 132 external items, so use zero-shot BGE for the primary effect study and disclose exposure when comparing adapted models. Check exact and near-duplicate text with source IDs, normalized strings, similarity search and human inspection. If group sizes or duplicates require adjustments, produce a new assignment and document the choice before scoring new variants.

### 3.2 Controlled question variants

Prepare a natural plain-Bangla version of each eligible source item. For citizen cases this should normally be the original stand-alone question. Record every human or AI-assisted transformation and preserve the original separately. On the same underlying item, generate the following conditions.

| Condition | Construction | What it tests |
|---|---|---|
| V0 — everyday Bangla prose | Ordinary description, with the facts and requested information preserved. | The common input against which changes are measured. |
| V1 — format only | Same wording broken into sentences/bullets or fixed slots. Keep words, amounts, names of roles and request unchanged. Use fixed neutral separators. | Organization independent of legal vocabulary. |
| V2 — terminology only | Same prose, facts and intent, with more precise legal register. Never add statute identifiers, new facts, the answer or a guessed legal conclusion. | Effect of specialist wording. |
| V3 — structured terminology | Apply the V1 organization to V2. | Whether combined changes interact. |
| V4 — English | Translate V0 faithfully in the same everyday register. | Language effect and target-language interaction. |
| V5 — Act information | In a separate oracle diagnostic, append the correct Act name or restrict retrieval to the correct Act. Compare these two conditions. Naturally citation-bearing stems are analyzed separately. | Conditional headroom from knowing the Act. |

Keep the published original stem as a reference condition. For originally English stems, construct and verify the everyday Bangla and English pair explicitly. Preserve the original registered meaning and record whether each form is human-written or AI-assisted. V0–V4 must have the same designated reference and contain no new citation cues. If an original mentions an Act or section, keep that information consistent in variants and analyze it in the cue-present subset. A controlled masking experiment can separately remove an explicit identifier where the remaining question stays meaningful.

The following fictional example illustrates the transformations without assigning a legal reference.

- V0 — আমি একটা দোকানে কাজ করি। গত দুই মাস বেতন পাইনি। কী করতে পারি?
- V1 — The same three sentences on separate lines, with identical words and punctuation.
- V2 — আমি একটি দোকানে কর্মরত। আমার গত দুই মাসের বেতন বকেয়া রয়েছে। কী প্রতিকার পাওয়া যেতে পারে?
- V4 — I work at a shop. I haven't been paid for the last two months. What can I do?

This illustration leaves the governing legal provision open. Real evaluated items need documented references, and reviewers must determine whether each variant preserves all material information. The test asks which cues a person needs to express and which ones a system can supply faithfully. Optional detail removal will be a separate stress test after review. Removing a decisive fact, negation, relationship, date or exception can change the applicable law. Treat this as a different information need and require clarification or re-annotation.

### 3.3 Annotate linguistic properties and reliability

Sorup maintains an item ledger in the team's approved private working area until release review. Each record should carry source/item ID, case/provision group, reference IDs, source URL and version, question text and language, condition, transformation provenance, reviewer flags and reasons, and explicit Act or section cues. Capture length and token counts, code-mixing, role/actor, issue or event, temporal and numerical facts, relations, requested remedy, whether the question is self-contained, specialist terms and overlap with the target text. Use tokenization and overlap metrics consistently. Do not infer demographic or dialect identity from a generated paraphrase.

Two bilingual reviewers independently judge variants for natural Bangla, equivalent intent, factual preservation and citation injection, blind to retrieved rankings. Use a two-way cross-review schedule so a person who writes one item reviews another person's item. Record initial agreement by criterion, all disputes, resolutions and rejection rates. Reviewers should inspect the question alone first. A qualified law collaborator checks whether the reference is supported, its version is compatible and changes in language preserve the legal applicability. The external paper's checked key is a useful source of citation evidence but does not independently validate new variants or exhaustively enumerate relevant provisions.

The team does not have legal training. Use AI assistance to prepare evidence packets with source citations, suggested transformations and possible inconsistencies, followed by human checking. Do not silently promote AI labels to expert-reviewed gold. Recruit a legal faculty member, advocate or legally trained postgraduate through the team/advisor for a bounded review, with a documented qualification, scope and acknowledgement/credit. If time or cooperation is limited, concentrate on citation-backed controls and explicitly bounded linguistic equivalence, and reduce or omit claims about arbitrary citizen questions. At the January gate report the number of eligible items, legally reviewed items, unresolved conflicts and data-release status.

## 4. Experiments in priority order

| ID | Experiment and control | Required output and decision |
|---|---|---|
| E1 | Reproduce cached direct BGE-M3 with Act titles and BM25 on the controlled development questions. Verify normalization, document template, model revision, no truncation and provision deduplication. | Establish reproducibility and identify remaining indexing or metric defects. |
| E2 | Compare V0–V4 with a fixed BGE-M3 and corpus. Apply exactly the same query text to BM25 and a second dense encoder if available. Use no gold metadata at inference. | Paired effect estimates for organization, vocabulary and language. Examine losses as well as wins. This is the primary scientific experiment. |
| E3 | Categorize failures at fixed rank budgets. Measure Act discovery, correct-provision candidate coverage and within-Act ranking. Compare textual known-Act cues, gold-Act restriction and direct retrieval. | Quantify the distinct failure stages and remaining recall ceiling. Keep oracle results separate from feasible methods. |
| E4 | Implement an intent-preserving adapter using the cues that helped E2. Start with a deterministic transformation or a small fixed Bangla-capable reformulation model, with original-query fallback. Compare original, adapted and fixed-budget fusion. | Select one adapter on development. Record added-cue errors, rejected rewrites, latency and paired effects. |
| E5 | If Act discovery is the dominant development failure, compare actual predicted-Act routing with direct retrieval and the earlier centroid baseline. Retrieve Act aliases/titles and short descriptions, combine candidate evidence, then allocate within-Act candidates plus direct fallback. | Measure Act coverage, candidate and final ranking at equal provision budget. Only include routing in the final method when it addresses a measured failure or establishes an informative negative result. |
| E6 (conditional) | If evidence supports a representation-learning failure and reliable training pairs exist, compare a small contrastive adaptation of BGE on equivalent query variants with evidence-backed positives and checked within-Act hard negatives. | Exclude held-out groups, keep baseline recipe comparable, measure three seeds if making a training-robustness claim. Stop if the supervision or compute cannot support the experiment. |
| E7 | Run the locked primary contrasts, baseline replication and selected method once on the reviewed new evaluation variants and source-reviewed citizen cohort. | Reproducible confirmation tables, uncertainty, error analysis and transparent reporting of prior stem/target exposure. |

For data collection and feature annotation, use the three people's Bangla language skills. The method should reduce the requirement that a user know specialist words. If an actual question is under-specified, a clarification prompt is more defensible than an invented fact or law citation. Any automatic adaptation is evaluated using the original user's input and the system-generated version, without access to the manual formalization, reference or gold Act.

All query variants against a cached dense index are comparatively cheap. Start on the existing CPU, cache unique embeddings and score the complete corpus. Use one Colab or Kaggle GPU for EmbeddingGemma 2 replication or a justified small contrastive experiment. The existing Colab experiments and return files are preserved for reference. Do not allocate GPU time to a new encoder or reranker until it answers one of E1–E7. Generation and data review are the primary work bottlenecks. A single reusable adapter is enough.

For workload planning, 132 base items with five versions each would yield up to 660 version records. At three minutes per independent linguistic review and two reviewers per version, budget up to 66 person-hours for reviewing alone, plus drafting, source checks and legal review. These are scheduling estimates. Use the first 12-item pilot to estimate the team's actual throughput, and prioritize the primary three Bangla conditions if capacity is insufficient.

### Metrics and analysis

- The proposed primary endpoint is **provision-level nDCG@10**, with two predeclared contrasts V1 versus V0 and V2 versus V0 on the no-identifier, source-controlled evaluation cohort using fixed zero-shot BGE-M3. Use binary designated-reference relevance and deduplicate chunks into provisions before assigning ranks. Freeze this endpoint and the analysis before evaluating the new held groups.
- Report Hit@1, Hit@10, Hit@100, true Recall@10 and @100, MRR@10 and the proportion of multi-reference queries for which every designated reference is retrieved. A hit measures any designated reference. One designated reference makes Hit and Recall equivalent. Precision@10 with a single known relevant reference and ten returned provisions is capped at 10% under those labels. Absolute recall and ranking should be interpreted with the known-reference label scope. Do not report general legal-answer accuracy from retrieval.
- Use 100 unique provisions as the candidate budget and 10 as the final display budget. Document the number of full-corpus model searches, candidate scores and query tokens. Fusion can use more encoding/search work. Report compute separately and include a comparable-budget direct baseline. Measure Act coverage at top 10, any designated reference in the candidate list, true candidate recall, final nDCG and complete coverage. At the item level, distinguish corpus/version or label problems, missing gold Acts, missing gold provisions despite the right Act, and ranking errors with the reference already present.
- Measure paired effect sizes, wins, losses, ties and 95% confidence intervals using bootstrap resampling of underlying provision-connected groups. Treat the two primary contrasts as a planned family and control multiplicity (Holm-adjusted paired tests when applicable). Check uncertainty and small subgroup counts. Language, code-mixing, question length and terminology feature associations are descriptive unless the cue is independently manipulated. Include explicit matched language/document-language slices and do not extrapolate sparse cells.
- Preserve each run's protocol version, git commit, command, source and corpus hashes, model revision, pooling/template/max length, package versions, device, seed, timings, split IDs and per-item results. Use versioned files in `results/runs/`, with a script generating every table. Record deviations and new versions in `DECISIONS.md`.

## 5. Work allocation

| Person | Primary ownership | Weekly deliverables | Cross-review |
|---|---|---|---|
| **Sarwad** | Research lead, hypothesis and related-work decisions, retrieval method and integration. | Protocol and literature matrix, E1/E2 pipeline, adapter/routing experiments on development, tracked code and experiment reports, draft introduction/related work/method. | Review Sifat's results against the protocol and Sorup's proposed transformations. |
| **Sorup** | Data, linguistic variants, source provenance and legal review coordination, future-evaluation custodian. | Source and eligibility ledger, reference and legal-version checks, question variants, independent review records, private evaluation packet, data/annotation and limitations draft. | Review query transformations, source groundings and data exposure. |
| **Sifat** | Evaluation, metrics, statistical analysis and reproducibility. | Split/duplicate audits, candidate/ranking diagnostics, result scripts, uncertainty and figures, independent reproduction of Sarwad's method, experiments/results draft. | Independent metric audit and variant review without access to rankings. |

All three read key papers, review variants they did not create, interpret results together, write and review the final paper. Sorup and Sifat keep new held-group variants and item-level results outside method development until evaluation. The original source stems are publicly known and their prior evaluation remains documented. Track actual individual contributions. Resolve final human author order and eligibility with the supervisor and prior Dhara contributors, including Iftiaq's existing credited work, before submission. Disclose relevant generative AI assistance under ACL policy. The authors remain human and accountable for every claim and citation. [ACL publication ethics](https://www.aclweb.org/adminwiki/index.php/ACL_Policy_on_Publication_Ethics)

First-week reading assignments follow the ownership. Sarwad examines Reza et al., Mina and CLAREX for overlapping methods and novelty. Sorup examines Mahadi et al., STARD and bBSARD for citation provenance, relevance and transformation review. Sifat examines the paraphrase-instability and cross-lingual-cost studies for experimental design, effect estimation and candidate-level analysis. Each records the exact section or table relevant to Dhara and one change that the paper requires in the study protocol.

Use a single weekly 30-minute research meeting. Each person posts a short asynchronous update before it with artifact links, the decision supported by the work and the next blocker. Each research pull request has one teammate review. Sifat can reproduce a result from the committed run record while Sorup checks release provenance. Create small topic branches from the shared research branch or reviewed master, with versioned outputs and no overwriting of frozen v1 files.

## 6. Schedule and acceptance-readiness gates

The [official BLP CFP](https://blp-workshop.github.io/cfp) announces the 15 February 2027, 23:59 AoE deadline (16 February, 17:59 in Bangladesh), notification 26 March, camera-ready 16 April. It allows up to eight pages for a full paper and four for a short paper under the ACL format and double-blind review. The team's internal submission target is **12 February**. Confirm the final portal, format and anonymity instructions when announced. Prioritize one strong regular Dhara paper.

| Week | Sarwad | Sorup | Sifat | Exit criterion |
|---|---|---|---|---|
| Dec 22–28 | Finalize novelty matrix and E1 protocol, verify baseline pipeline, define transformations. | Reconstruct source mappings, legal-version and eligibility audit, recruit bounded legal review, draft first 12 development items. | Confirm group split, metrics, dedup and exposure checks, prepare result templates and sample cross-review. | Agreed research question, checked baseline and a feasible variant/review process. |
| Dec 29–Jan 4 | Run controlled pilot E2/E3 on reviewed development items, inspect failures and choose one primary method direction. | Complete 24–36 reviewed development items, document exclusions and variant fidelity, confirm citizen feasibility. | Produce paired pilot estimates, stage taxonomy and reproducibility checks. | **Jan 4 go/no-go review.** Credible gap, reliable examples and an interpretable experimental signal or well-defined negative finding. |
| Jan 5–11 | Implement selected adapter or routing using development feedback. | Prepare remaining eligible, reviewable evaluation variants. Aim to cover the 88 assigned stems and a bounded citizen cohort. | Finalize split, review evaluation data, preregister metrics and contrasts, check hashes and training overlap. | Frozen evaluation protocol and held-group packet reserved for final evaluation. |
| Jan 12–18 | Complete E4/E5 and pick one final method by dev performance and fidelity. Consider E6 if justified. | Complete legal and bilingual adjudication, document decisions and exclusions. | Run second-encoder/lexical checks on development, verify compute comparison, freeze code and model choices. | **Jan 18 method lock.** Reproducible baseline, fixed method, approved data and documented unresolved limits. |
| Jan 19–25 | Support locked run, analyze method failures only after the run is complete. | Release held variants to evaluation, check selected examples and legal interpretation. | Execute E7, paired analysis, tables and figures, and retain all outputs. | Final results available with paired uncertainty and error evidence. Method remains locked. |
| Jan 26–Feb 1 | Draft introduction, research question, literature and method. | Draft dataset, linguistic annotation, review and limitations. | Draft experimental setup, results, figures and reproducibility. | Complete manuscript with every result traced to a script artifact. |
| Feb 2–7 | Integrate arguments and run a novelty/claim check with the supervisor. | Verify sources, licenses, version provenance and human/AI contribution disclosure. | Independently reproduce core table and run reviewer-style checks. | **Feb 7 manuscript freeze.** One coherent paper at the length justified by evidence. |
| Feb 8–12 | ACL template, final proofreading and submission coordination. | Confirm author/contributor approval and release materials. | Validate anonymous artifact, all references, tables and formatting, and run required checks. | All human authors approve, submit by Feb 12 when portal is available, save submission receipt. |
| Feb 13–15 | Contingency for portal or formatting issues. | Review final files and notices. | Verify submitted version. | Official deadline satisfied. |

### Start during the next seven days

1. **22–23 December:** read the related-work/design note and closest papers. Sarwad creates the agreed one-paragraph problem and hypothesis ledger. Sorup brings the public control source and begins eligibility checks. Sifat verifies scripts and the group assignments.
2. **24–26 December:** Sarwad implements the paired-condition evaluator using the existing provision metrics. Sorup drafts the first 12 development pairs from question text alone. Sifat and Sarwad independently review assigned variants, with Sorup reviewing work written by others. Record the review time and legal uncertainties.
3. **27–28 December:** run the first checked items with BGE/BM25 using the same corpus and candidate budgets. Compare per-item effects, repair protocol problems, and choose the feasible sample size from actual reviewer throughput. No evaluation-group variants are scored during the pilot.

By the protocol freeze, Sarwad owns `configs/blp_cue_study_v1.json` (conditions, model revisions, budgets and primary comparisons), Sorup owns the private variant ledger and review records under `data/interim/blp_2027/`, and Sifat owns the versioned evaluation-group/exposure audit and result files under `results/runs/`. These are planned deliverables. Use [`docs/research/README.md`](README.md) to locate the existing inputs and earlier experiments.

### Decision rules for 4 and 18 January

- Continue toward a full paper when the paired evaluation is defensible and the result or failure analysis is sufficiently informative beyond existing studies. A narrowly scoped short paper is appropriate for a smaller reliable dataset or a precise result with fewer experiments. Size estimates of 24–36 pilot and up to 88 held items are planning targets, not minimum scientific validity criteria.
- If most proposed transformations cannot be judged equivalent, narrow the primary contrasts to formatting and faithfully checked translation, or use citation-verified items with expert input. If independent legal review cannot be obtained, report known-reference recovery only and limit the citizen transfer claims accordingly.
- If formal vocabulary or formatting has no reliable effect, report uncertainty and inspect single-cue counterexamples and the language/Act-discovery diagnosis. Do not switch metrics, choose easier gold cases or use test results to search for a gain.
- If the literature reveals essentially the same experiment and the team has no distinct evidence to contribute, revise the hypothesis or reduce the scope before preparing more data. A genuinely new cue study matters more than publication of another pipeline comparison.
- Shared-task work is an optional fallback or later separate project. The existing [workshop and shared-task requirements](blp-2027-official-requirements.md) cover BanglaKnight, multilingual cultural QA and the BLP Datathon. Their competition timelines overlap this pilot and evaluation. Commit a separate workstream only if Dhara's January gate fails or the team has explicitly allocated extra capacity and can follow organizer rules.

## 7. Manuscript, artifacts and what reviewers should see

Prepare a regular empirical NLP paper centered on the controlled cue study. A full-paper outline is (1) motivation and research gap, (2) related work on Bangla register, cross-lingual IR and statutory retrieval, (3) corpus and two source cohorts, (4) paired transformations and evaluation, (5) cue effects and replication, (6) retrieval-stage diagnostic and selected intervention, (7) limitations, responsible release and conclusion. Include a worked question pair with its Act/provision recovery and a failure case. Keep legal-answer generation, classifiers, tagging, and the earlier coursework system as concise project context when relevant.

The manuscript will use the following tables, figures and examples.

- **Table 1:** cohort, unique groups, designated reference count, source/target language, cue distribution, exclusions and reviewer agreement.
- **Table 2:** fixed-encoder paired effects for V0–V4, including confidence intervals. A compact second-encoder or lexical replication distinguishes model-dependent effects.
- **Figure 1:** effect estimates by controlled cue, and by document language where the sample supports it.
- **Table 3 or Figure 2:** candidate and provision ranking breakdown, known-Act oracle and actual adapter/routing results at fixed budgets.
- **Qualitative evidence:** failure categories with reviewed examples, including misleading terminology, missing facts, cross-language mismatch, wrong Act, a missing candidate and label/version uncertainty. Record when a question cannot be safely reformulated.

The release package consists of a documented corpus snapshot or lawful reconstruction recipe, dataset version/provenance, paired-condition IDs and any text cleared for release, hashes, splits, source mapping, experiment code, model revisions, prompts, outputs and the analysis scripts. Keep private citizen text and unchecked derived variants in approved local storage. Public official data licenses and the original BLAD source and transformations require attribution. Reproduce from a clean checkout or list the exact privately supplied inputs and hashes for nonpublic-data runs. Preserve the already published course material and acknowledge prior contributions.

The anonymous submission should omit identifying repository links and author names in artifacts provided to reviewers, following BLP's final instructions. Keep the named project GitHub repository for team collaboration. Publish an anonymized artifact for review if necessary. Disclose generative AI assistance where applicable, including transformation drafting, coding and writing. Human authors verify the work, check all cited sources and assume responsibility. [ACL anonymity guidance](https://aclrollingreview.org/anonymity/), [ACL publication ethics](https://www.aclweb.org/adminwiki/index.php/ACL_Policy_on_Publication_Ethics)

By manuscript freeze, every proposed conclusion needs its exact population, controlled comparison, metric, run ID, quantitative uncertainty and relevant limitations. Require an independent teammate to reproduce the main result and a reviewer to challenge the novelty, causal interpretation, annotation scope and practical implications. A paper with credible evidence that explains the behavior of Bangla retrieval systems serves the workshop's research interests even when an expected improvement is absent.

## 8. Main research risks and responses

| Risk | Response |
|---|---|
| A source-to-citizen difference is mistaken for a language or structure effect. | Use matched question variants and report populations separately. |
| Reformulations contain hidden Act/section cues or change legal facts. | Question-only drafting, blind independent review, fidelity audit, explicit cue-oracle condition and exclusions. |
| Citizen labels have incomplete or incorrectly mapped references. | Evidence-backed bounded cohort, qualified review, versioned corrections and limited claim scope. |
| A model learns evaluation targets or similar supervised examples. | Provision-connected groups, source-case and semantic duplicate checks, prior exposure flags and final evaluation custody. |
| A new method performs well only with access to the gold Act. | Report gold-Act as oracle and test predicted routing separately using only accessible inputs. |
| No model gain or limited compute. | Prioritize paired analysis on existing indexes, one carefully selected intervention and exact uncertainty. |
| Related work removes novelty or the data cannot substantiate the broader claim. | Revisit the gap by 4 January, narrow to a defensible finding, and choose the appropriate submission format. |
