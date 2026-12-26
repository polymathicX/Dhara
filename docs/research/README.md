# BLP 2027 research workspace

- [Working manuscript sections](BLP_2027_MANUSCRIPT_DRAFT.md)
- [Matched fine-tuning design and GPU runbook](GPU_JOBS.md)

## Current plan

- [Team handoff and starter prompts](HANDOFF.md) — named workstreams, starting commands and progress logs.
- [Team plan, version 3](BLP_2027_TEAM_PLAN.md) — research question, evidence, remaining work, owners, dates and answers to likely reviewer questions.
- [Novelty matrix](BLP_2027_NOVELTY_MATRIX.md) — closest studies, what each leaves open, and claims to avoid.
- [Claims and evidence](blp-2027-claims.md) — what the paper may say, with the limit of each claim.
- [GPU jobs](GPU_JOBS.md) — six jobs for the university GPU and how to run them.
- [Confirmatory protocol](../../configs/blp_demand_study_v1.json) — the one locked test on 100 reserved advocate articles.
- [Related work for plan version 2](BLP_2027_RELATED_WORK_AND_DESIGN.md) and [the control split](../../results/runs/blp_control_group_split_v1.json) — background for the earlier wording study, which is now optional.

## Evidence and reproduction

All recorded experiments are exploratory. The only confirmatory test planned is the one on the reserved advocate articles. Existing `R@k` fields in legacy run schemas represent any-hit success, written as Hit@k in research prose. `Recall@k` measures the fraction of designated provisions recovered.

| Experiment | Code | Frozen outputs |
|---|---|---|
| Dense index assembly and unified evaluation | [77](../../scripts/77_build_dense_index_cpu.py), [78](../../scripts/78_unified_benchmark.py) | [Unified run](../../results/runs/unified_benchmark_v1.json), [Tables](../../results/tables/unified_benchmark_v1.csv), [Paired comparisons](../../results/tables/unified_benchmark_v1_compare.csv), [CPU preflight](../../results/runs/cpu_preflight_20261217.json) |
| Legacy labels, exposure and wording pilot | [79](../../scripts/79_gold_audits.py), [80](../../scripts/80_register_pair_probe.py) | [Audit](../../results/runs/gold_audits_v1.json), [Register pilot](../../results/runs/register_pair_probe_v1.json) |
| EmbeddingGemma 2 | [81](../../scripts/81_embeddinggemma2.py), [82](../../scripts/82_compare_embeddinggemma2.py) | [CPU pilot](../../results/runs/embeddinggemma2_cpu_pilot_v1.json), [Returned GPU artifacts](../../results/embeddinggemma2_standalone_results_v1), [Paired results](../../results/runs/embeddinggemma2_paired_v1.json) |
| BGE/Gemma rank fusion and Qwen reranking | [83](../../scripts/83_hybrid_rerank.py), [84](../../scripts/84_analyze_hybrid_rerank.py), [85](../../scripts/85_retrieval_ceiling.py) | [BGE candidate cache](../../results/runs/bge_acttitle_candidates_v1.json), [Returned GPU artifacts](../../results/hybrid_rerank_v1_qwen_results), [Paired results](../../results/runs/hybrid_rerank_analysis_v1.json), [Candidate ceiling](../../results/runs/retrieval_ceiling_v1.json) |
| Development translation and Act oracle | [86](../../scripts/86_development_retrieval_diagnostic.py) | [Run](../../results/runs/development_retrieval_diagnostic_v1.json) |
| External source mapping and baseline | [92, fetch](../../scripts/92_fetch_mahadi_control.py), [87, map](../../scripts/87_map_external_legal_control.py), [88, evaluate](../../scripts/88_external_control_baseline.py), [89, compare](../../scripts/89_compare_control_and_citizen.py) | [Mapping](../../data/processed/mahadi_control_provision_map_v1.jsonl), [Mapping report](../../results/runs/mahadi_control_mapping_v1.json), [Baseline](../../results/runs/mahadi_control_baseline_v1.json), [Comparison](../../results/runs/citation_control_comparison_v1.json) |
| Grouped future-variant assignment | [90](../../scripts/90_split_blp_controls.py) | [Proposed group split](../../results/runs/blp_control_group_split_v1.json) |
| Pilots behind protocol v2 | [94](../../scripts/94_question_shape_pilot.py), [95](../../scripts/95_gap_decomposition.py), [96](../../scripts/96_oracle_cue_ladder.py) | [Question shape](../../results/runs/question_shape_pilot_v1.json), [Gap decomposition](../../results/runs/gap_decomposition_v1.json), [Oracle cue ladder](../../results/runs/oracle_cue_ladder_v1.json) |
| Cue study runner | [97](../../scripts/97_run_cue_study.py), [protocol](../../configs/blp_cue_study_v2.json) | No study results yet |
| **Answered questions** (plan version 3): fixed list on four benchmarks | [98](../../scripts/98_question_blind_control.py) | [Run](../../results/runs/question_blind_control_v1.json) |
| Labels from sections printed by advocates | [99](../../scripts/99_build_advocate_citation_set.py) | [Section IDs and URLs](../../data/processed/advocate_citations_v1.jsonl). The text is private. |
| Answered-question adapter on Dhara, controls and limits | [100](../../scripts/100_answered_question_adapter.py), [module](../../src/dhara/adapter.py) | [Run](../../results/runs/answered_question_adapter_v2.json) |
| Sections or wording, Dhara and ILSIC | [101](../../scripts/101_wording_or_demand.py) | [Run](../../results/runs/wording_or_demand_v3.json) |
| Confirmatory test on reserved articles | [102](../../scripts/102_score_reserved_articles.py) | [Rehearsal on development articles](../../results/runs/demand_rehearsal_v2.json). The real run comes after the lock. |
| How often was the section answered before? Four collections | [103](../../scripts/103_answered_before.py) | [Run](../../results/runs/answered_before_v1.json) |
| The same test question without its training questions about the same section | [108](../../scripts/108_same_section_removed.py) | [Run](../../results/runs/same_section_removed_v1.json) |
| The same test question without the training questions closest to it | [109](../../scripts/109_close_questions_removed.py) | [Run](../../results/runs/close_questions_removed_v1.json) |
| Against published retrievers on BSARD and STARD | [107](../../scripts/107_published_benchmarks.py) | [Run](../../results/runs/published_benchmarks_v1.json) |
| Fine-tuned encoder and LLM jobs (GPU) | [104](../../scripts/104_finetune_query_encoder.py), [105](../../scripts/105_llm_jobs.py) | Not run yet |
| Rerun on another machine, independent recomputation and method audit | [110](../../scripts/110_compare_reruns.py), [111](../../scripts/111_independent_recompute.py), [112](../../scripts/112_audit_demand_method.py) | [Comparison](../../results/runs/rerun_comparison_sifat_v1.json), [recomputation](../../results/runs/independent_recompute_sifat_v1.json), [audit](../../results/runs/method_audit_sifat_v1.json) |
| Agreement of two readers on printed citations | [113](../../scripts/113_citation_agreement.py) | [Row keys](../../data/annotation/citation_agreement_rows_v1.csv). The answers are open. |
| Tied scores on the articles, and wording on asked against other sections | [114](../../scripts/114_audit_followup.py) | [Run](../../results/runs/audit_followup_v1.json) |
| All results of plan version 3 in one table | [106](../../scripts/106_demand_tables.py) | [Table](../../results/tables/demand_study_v1.csv), [figures](figures) |
| Provisional AI citation audit | [93](../../scripts/93_validate_ai_review.py) | [Review proposals](../../data/processed/annotation_ai_review_v1.jsonl), [Integrity report](../../results/runs/annotation_ai_review_validation_v1.json) |

Run the following commands from the repository root to fetch the public external source, verify it and reproduce the group assignment.

```bash
python scripts/92_fetch_mahadi_control.py
python scripts/90_split_blp_controls.py --out results/runs/blp_control_group_split_v2.json
```

The v1 assignment records the scikit-learn version, seed and exact item/group IDs. The assignment is a proposal, pending eligibility and semantic near-duplicate review. The source material comes from [Mahadi et al., NLLP 2026](https://aclanthology.org/2026.nllp-1.24/) and its [pinned research repository](https://github.com/m-mahadi/bangladesh-legal-qa/tree/8b698ed4128b5c3fb7c3c36fd6044248af97bdf2). The fetch script preserves its license and source metadata. Review the upstream terms before redistribution.

The existing repository includes `data/processed/corpus_v1.jsonl.gz`. For scripts that require the uncompressed corpus, restore it once locally from a clean checkout with this command.

```bash
python -c "import gzip, shutil; source=gzip.open('data/processed/corpus_v1.jsonl.gz','rb'); target=open('data/processed/corpus_v1.jsonl','xb'); shutil.copyfileobj(source,target); target.close(); source.close()"
```

The decompressed corpus hash is `e314ab99f861a6bbec01b22071e8c376c3eefeb1d5ff544fd5a8037243a3d144`. The `.gitattributes` entries preserve the recorded working-tree byte representation of hash-dependent inputs on different operating systems. Raw corpus and model indexes are local artifacts. The existing Act-title index originated from a Colab float16 run (the historical index manifest, model revision recorded in the later development diagnostic and BGE cache describe it). A fresh CPU index is a new numerical baseline, not a guaranteed byte-for-byte reconstruction. Record its new manifest and run ID.

The original scripts retain their historical v1 outputs. For code with a fixed output name, reproduce in a disposable working copy using a new output version or a separate output directory. Preserve committed v1 artifacts. Scripts accepting `--out` or `--run-id` should use a new filename when the recorded output already exists. See the code for required local model indexes and historical input files.

The development translation experiment also requires the private `data/processed/dev_translation_codex_v1.jsonl`. It contains the question ID, source-question SHA-256, and English translation (among other provenance fields). Its recorded file hash is `0d72f7b0d0b21966d3bf28ad9db06a6be81ded1d776270cbf5c5debc315e629c`. Obtain a cleared copy from the responsible data owner before reproducing that run. The saved numerical diagnostic and generating code are available publicly. [Script 93](../../scripts/93_validate_ai_review.py) reproduces the earlier local AI citation-integrity check. The original report is preserved and legal correctness requires separate qualified review.

## Standalone Colab notebooks

The public repository contains clean notebook templates and a builder. Each generated notebook includes the relevant local inputs and scripts. It can run independently in a fresh Colab GPU runtime without Google Drive or a separate data upload. The builder validates the original corpus, probe, projected gold and cached BGE hashes against recorded manifests.

```bash
python scripts/91_build_blp_notebook.py --experiment gemma2 --out notebooks/colab_embeddinggemma2_standalone_v2.ipynb
python scripts/91_build_blp_notebook.py --experiment hybrid --out notebooks/colab_hybrid_rerank_standalone_v2.ipynb
```

Open the generated file, select a GPU, and run all cells. Download the results archive before the runtime ends. The hybrid template defaults to the actual Qwen model from the returned experiment. These are reproducible historical diagnostics. The current paired cue study uses the existing index first and schedules additional GPU work only when justified by its development results.

The generated notebooks contain processed question text and corpus data. They are ignored by Git and must be kept in approved private storage pending release review. The same applies to embedded input archives and private derived translations. Public result artifacts contain scores, IDs and manifests. The [archived upload/Drive notebook](../../notebooks/archive/colab_embeddinggemma2_v1.ipynb) documents the older workflow.

## Earlier research and venue information

- [BLP requirements and shared tasks](blp-2027-official-requirements.md)
- [Earlier BLP submission roadmap](BLP_2027_SUBMISSION_ROADMAP.md)
- [IDAA versus BLP](IDAA_VS_BLP_2027.md) and [IDAA requirements](idaa-2027-official-requirements.md)
- [Model selection](MODEL_SELECTION_2026_12_15.md) and [reranker comparison](reranker-candidates-2026-12-15.md)
- [Annotation feasibility](legal-annotation-feasibility-2026-12-21.md) and [AI audit pilot](ai-annotation-review-pilot-2026-12-21.md)
- [Question sources](question-sources.md)
- [Historical September roadmap](archive/ROADMAP.md) and [September results](archive/RESULTS_2026-09-25.md)

The dated documents preserve the reasoning and evidence at their original research stages. Use the current team plan for any prospective work.
