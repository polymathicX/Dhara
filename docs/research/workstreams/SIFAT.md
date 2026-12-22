# Sifat — evaluation, statistics and reproducibility

[Team handoff](../HANDOFF.md) · [Research plan](../BLP_2027_TEAM_PLAN.md#metrics-and-analysis) · [Research artifacts](../README.md)

**Current milestone:** December 22–28, 2026. Verify split and metric integrity and prepare the paired evaluation analysis for the first reviewed pilot.

## Work queue

- [ ] **Environment and split verification.** Run `python -m pytest -q -p no:cacheprovider`. Read the [group assignment](../../../results/runs/blp_control_group_split_v1.json), then run `python scripts/90_split_blp_controls.py --out results/runs/blp_control_group_split_reproduction_v1.json` (choose a new version if the output exists). Compare item IDs, provision IDs and language counts against the committed assignment. Record exact versions and prior exposure. Complete when group/item overlap is zero, any reproduction discrepancies are explained, and the baseline test result is recorded. Report semantic near-duplicate and cross-source checks as pending until actually completed.
- [ ] **Metric audit and analysis interface.** Inspect [`src/dhara/metrics.py`](../../../src/dhara/metrics.py), [`scripts/78_unified_benchmark.py`](../../../scripts/78_unified_benchmark.py) and existing tests. Coordinate with Sarwad on the ranking input schema and Sorup on the variant/group and reference schema. Verify unique-provision ranking, any-hit vs true Recall, nDCG@10, Act discovery and all-reference completeness. Use small hand-calculated cases to establish correctness, including duplicates and multiple references. Complete when the agreed metrics pass these checks and the interface is documented in the protocol. Avoid changing legacy metrics used by existing reports without a compatibility plan.
- [ ] **Paired analysis.** Read the paraphrase-instability and cross-lingual-cost papers in the related-work note and record implications for paired statistics. Build a small reusable analysis script/module for the protocol's primary contrasts, paired wins/losses/ties, group-resampled intervals, and candidate-stage failures. Coordinate the output names with Sarwad. Validate on synthetic rankings with known results. Complete when reproducible per-condition and paired tables can be generated without reading any final held-variant results.
- [ ] **Pilot and January 4 decision.** Once Sorup's reviewed development variants and Sarwad's rankings are available, produce versioned pilot tables and error categories, with item/group counts, limitations and uncertainty. Evaluate method feasibility together. Keep the review process blind to rankings until the linguistic judgments are recorded.
- [ ] **Final evaluation.** Follow the January 5–25 schedule for semantic duplicates/exposure checks, protocol and method freeze, grouped final analysis and independent reproduction. Preserve custody with Sorup. Evaluate new held variants after the January 18 lock, and document deviations before interpreting results.

## Inputs and dependencies

- [External mapping](../../../data/processed/mahadi_control_provision_map_v1.jsonl), [baseline](../../../results/runs/mahadi_control_baseline_v1.json) and [candidate ceiling](../../../results/runs/retrieval_ceiling_v1.json).
- The existing evaluation population is exploratory. The published control stems have already been scored. Newly prepared evaluation variants and documented supervised-target exposure matter for the final study.
- Sarwad owns retrieval/encoding and the method runner. Sorup owns source eligibility and linguistic review. Split verification and synthetic metric checks can start immediately.

**Starting status (22 December):** the original repository tests passed in the research lead's environment, and the proposed 44/88 split was reproduced. Independent verification in Sifat's environment, the paired evaluator and new pilot analysis remain open.

## Session log

Append dated entries with artifact paths and commit, exact commands and actual results, unresolved data or measurement issues, dependencies and next task. Maintain frozen results and document any metric version changes.
