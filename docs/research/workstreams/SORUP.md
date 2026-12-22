# Sorup — data, Bangla variants and review

[Team handoff](../HANDOFF.md) · [Research plan](../BLP_2027_TEAM_PLAN.md#3-build-the-evaluation-that-answers-the-question) · [Annotation feasibility](../legal-annotation-feasibility-2026-12-21.md)

**Current milestone:** December 22–28, 2026. Establish reliable source-controlled questions and the first 12 development items for linguistic review. The January 4 target is 24–36 reviewed development items, subject to feasibility.

## Work queue

- [ ] **Source and provenance.** Run `python scripts/92_fetch_mahadi_control.py` from the repository root. Read the upstream license and [mapping report](../../../results/runs/mahadi_control_mapping_v1.json). Read Mahadi et al., STARD and bBSARD from the related-work note and record their implications for citation recovery and question transformations in the session log. Complete when the source and license hashes match, and the origin and scope of the labels are documented.
- [ ] **Development eligibility audit.** Read the [group assignment](../../../results/runs/blp_control_group_split_v1.json), use its 44 `partitions.development.item_ids`, and preserve its proposed status. In the private `data/interim/blp_2027/` area, create `control_eligibility_v1.jsonl` with item ID, source version, self-contained stem decision, citation-cue flag, provision mapping/version review status and exclusion or uncertainty reason. Inspect source references in a separate verification pass. Complete when each development item has an explicit eligibility decision or pending reason and 12 eligible items are selected independently of item-level retrieval scores.
- [ ] **Question variants.** Follow team plan section 3.2. Draft V0–V4 for the selected 12 items from question text alone. Prioritize V0–V2 when review capacity is limited. Preserve facts, intent, negation, amounts and relationships. Keep original identifiers consistent and prevent new Act/section or answer clues. Store versioned `data/interim/blp_2027/control_dev_variants_v1.jsonl` with stable item and variant IDs and documented provenance. Complete when the selected items have the planned variants, each format-only transformation retains the same words, and all conditions have explicit review status. Drafts are provisional until reviewed.
- [ ] **Independent review and handoff.** Arrange bilingual cross-review with Sarwad and Sifat for semantic equivalence and cue injection. Prepare a bounded evidence packet for a legally trained collaborator to assess version and applicability. Record reviewer decisions, disagreement, rejection and unresolved items. Share the approved development variant IDs and private inputs with the method/evaluation owners through the team's agreed storage. Complete when reviewed items and their limitations are identifiable and the workstream reports the actual review count. Use the January 4 gate to decide the remaining review work.
- [ ] **Future-evaluation custody.** After the development pilot, follow the January 5–18 schedule. Keep newly drafted held-group text, review decisions and item-level final scores outside method development. Coordinate semantic duplicate and provision-group checks with Sifat. Freeze the final packet before evaluation and record its hashes. Keep existing public source exposure documented.

## Inputs and dependencies

- `data/processed/mahadi_control_provision_map_v1.jsonl` and the [pinned source fetcher](../../../scripts/92_fetch_mahadi_control.py).
- Sarwad coordinates the shared variant interface and primary conditions. Sifat coordinates split and review integrity checks. First-pass source eligibility and draft pairs are independent of GPU access.
- AI assistance can propose variants or citation checks. Human bilingual review establishes linguistic fidelity within its documented scope, and legal applicability requires an appropriately qualified reviewer. Published answer keys support known-reference recovery.

**Starting status (22 December):** 132 mapped external items are available, with a proposed 44/88 development/future-evaluation split. The source version audit, new variants, independent reviews and legal review remain open.

## Session log

Append a dated entry with the task, public artifact paths and private artifact IDs/hashes, counts, validation, pending human reviews, and next task. Keep personal narratives and privately held variant text out of the public log.
