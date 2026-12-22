# Dhara: bounded AI review pilot

Prepared 21 December 2026. This is an AI-assisted audit of legacy labels, not an expert adjudication, new benchmark, or independent test set. The machine-readable review is [annotation_ai_review_v1.jsonl](../../data/processed/annotation_ai_review_v1.jsonl). Existing corpus, questions and gold labels were not changed.

## Selection and exposure

Selected the first three answerable legacy questions encountered in the existing `data/interim/lawyer_answers.jsonl` file whose `names_section` metadata is true. This is a convenience sample enriched for explicit citations, not a random sample. The metadata is not a complete citation detector. No corpus-wide annotation error rate can be estimated from these items.

The assistant saw questions, published replies, legacy qrels and candidate statutory text. These are non-blind reviews of already inspected questions. They cannot serve as independent agreement measurements, unaided annotations or fresh confirmation data. No new model was trained, benchmarked or selected using these reviews.

## Findings requiring review

| Question ID | Citation-to-corpus evidence | Consequence for the audit |
|---|---|---|
| `prot_0073_06` | Published reply cites Muslim Family Laws Ordinance 1961 section 7; the corpus contains `family_305_s7`. | This explicit citation is absent from legacy qrels. It concerns divorce procedure, while the question also concerns bail and criminal allegations. Do not treat one cited section as the complete answer. |
| `prot_0094_01` | Published reply cites Penal Code section 420; `criminal_procedure_11_s420` is already labeled. It also cites a historical cyber statute. | The citation match supports a narrow consistency check. Applicable dates and the conditional compensation label still require review. |
| `prot_0096_01` | Published reply cites Government Service Act 2018 section 42; the corpus contains `other_1271_s42`. The sole existing qrel is `family_305_s7`. | Prioritize the missing employment-related candidate. A criminal case and a conviction are distinct, so section 42 alone does not settle the entire question. |

The evidence comes from the local frozen corpus and locally held published replies. Official pages were consulted for the [Muslim Family Laws Ordinance](https://bdlaws.minlaw.gov.bd/act-print-305.html), [Penal Code section 420](https://bdlaws.minlaw.gov.bd/act-11/section-3366.html), and [Government Service Act](https://bdlaws.minlaw.gov.bd/act-print-1271.html). Live retrieval was intermittent, and current consolidated pages do not establish historical applicability. This audit does not assert complete legal answers or guarantee the accuracy of the published advice. Original author, article date and source attribution must be verified before describing a source as lawyer-authored in a release.

No source questions or copyrighted advice have been copied into the review artifact. The artifact records IDs, provision references and AI-authored reasoning. Its proposed actions are review requests, not changes to gold labels.

Integrity checks are recorded in [annotation_ai_review_validation_v1.json](../../results/runs/annotation_ai_review_validation_v1.json), produced by `.scratch/blp-research/validate_ai_review_v1.py`. The equivalent public validation command is `python scripts/93_validate_ai_review.py --out results/runs/annotation_ai_review_validation_v2.json`. It checks question and provision membership, provenance flags and differences from legacy relevance labels. Legal correctness still requires domain review. The script uses exclusive output creation to preserve versioned results.

## Consequence for model selection

Existing data are sufficient to start controlled zero-shot model comparisons. This sample does not establish whether training data volume or quality is sufficient for reliable adaptation, nor whether label issues explain low retrieval scores. It establishes concrete reasons to inspect labels before interpreting model rankings as legal correctness.

Evaluate stronger retrieval and a bounded label audit together. Keep the legacy population visible, do not score only handpicked model errors, and report results on any reviewed subset separately. If expert access is unavailable, scope a source-citation-recovery study honestly; uncited provisions remain unjudged rather than automatically irrelevant. See [annotation feasibility](legal-annotation-feasibility-2026-12-21.md).
