# Sarwad — research lead and retrieval method

[Team handoff](../HANDOFF.md) · [Research plan](../BLP_2027_TEAM_PLAN.md) · [Related work](../BLP_2027_RELATED_WORK_AND_DESIGN.md)

**Current milestone:** December 22–28, 2026. Establish the research protocol and development retrieval baseline. Subsequent milestones and experiment IDs are in the team plan, sections 4 and 6.

## Work queue

- [ ] **Research gap.** Read Reza et al., Mina and CLAREX from the related-work note. Record the task, input assumptions, outcomes, overlap and remaining empirical question. Save the matrix in `docs/research/BLP_2027_NOVELTY_MATRIX.md`. Complete when each closest study has an attributable citation and a precise implication for Dhara's experiment.
- [ ] **Protocol and interfaces.** Draft `configs/blp_cue_study_v1.json` from the team plan. Specify the question conditions, fixed BGE/BM25 controls, model revisions, query and document templates, provision candidate budget, primary contrasts and versioned input/output conventions. Coordinate the variant and result interfaces with Sorup and Sifat. Complete when both owners can create or consume the planned inputs without ambiguity and the protocol has been reviewed. Keep review-dependent decisions explicitly pending.
- [ ] **Development retrieval runner (E1/E2).** Start with [`scripts/78_unified_benchmark.py`](../../../scripts/78_unified_benchmark.py), [`scripts/86_development_retrieval_diagnostic.py`](../../../scripts/86_development_retrieval_diagnostic.py), and [`scripts/88_external_control_baseline.py`](../../../scripts/88_external_control_baseline.py). Inspect local indexes and the pinned model/corpus manifests before building anything. Reuse the existing query encoding and corpus retrieval logic for the source-controlled development variants. Emit provision-deduplicated rankings and run provenance for Sifat's analysis. Complete when a toy input works and the reviewed development pilot can be scored with the agreed interface. Sifat owns the scoring/statistics implementation.
- [ ] **January 4 decision.** With reviewed development variants and Sifat's diagnostic, decide which question-only adaptation or predicted Act routing experiment is justified. Record the decision, evidence and uncertainty in `DECISIONS.md`. Continue with the relevant E3–E6 tasks and the subsequent schedule in the plan.

## Inputs and dependencies

- Existing [development diagnostic](../../../results/runs/development_retrieval_diagnostic_v1.json), [external baseline](../../../results/runs/mahadi_control_baseline_v1.json) and [BGE candidate cache](../../../results/runs/bge_acttitle_candidates_v1.json).
- Sorup provides reviewed development variants and their eligibility metadata. Use synthetic toy records to test the runner while human review is pending.
- Sifat provides the metric definitions, grouped comparison tooling and leakage checks. Preserve the held evaluation variants for the locked final experiment.

**Starting status (22 December):** the legacy baseline, external mapping, baseline and proposed group assignment are available. The new paired study protocol, reviewed variants, method and confirmation runs remain open.

## Session log

Append a dated entry after each session, with task, completed artifacts and commit, validation commands/results, teammate dependencies, and the next incomplete task. Update the queue only after the acceptance criterion has been met.
