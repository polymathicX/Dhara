# Dhara: feasible legal annotation without law-trained authors

Checked 21 December 2026. This note revises the annotation assumption in the December BLP roadmap: agreement between two non-lawyer authors does not establish the legal correctness or completeness of question-to-provision labels. No new annotations or expert reviews have been completed by this research.

## What published work actually did

**BSARD used an existing expert knowledge source.** Its authors partnered with Droits Quotidiens, whose six experienced jurists prepared anonymized citizen-facing questions, answers, and references to relevant statutory articles. The researchers obtained permission to collect these materials, refined questions, and parsed/matched the supplied article references to their corpus. They filtered out references that could not be represented at the desired article granularity. This supports a citation-grounded collection strategy; it does not establish that arbitrary advice columns provide complete relevance judgments. [Original ACL paper, section 3.1](https://aclanthology.org/2022.acl-long.468.pdf).

**CUAD used trained students under expert quality control.** Law students received lawyer-designed category training and detailed annotation instructions. The paper reports substantial training and multiple additional verifications per annotation; the project describes experienced-lawyer supervision. The transferable lesson is a division of labor with domain supervision, not that any law student is automatically an expert. Dhara need not copy CUAD's annotation scale or training hours. [Original NeurIPS paper](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/file/6ea9ab1baa0efb9e19094440c317e21b-Paper-round1.pdf), [project description](https://www.atticusprojectai.org/cuad/).

**Existing expert labels can also be repurposed.** LegalBench-RAG traces retrieval evidence back to the source documents of existing legal datasets. Reuse can avoid independently inventing legal answers, but the resulting task inherits its source domains and annotation limits. It does not validate Bangladeshi citizen questions. [Original LegalBench-RAG paper](https://arxiv.org/html/2408.10343v1).

## Recommended Dhara protocol (our proposal, not a BLP requirement)

1. **Prepare evidence, not legal conclusions.** The NLP team can collect sources, preserve original question and published answer separately, extract explicit Act/section citations, resolve unambiguous identifiers, deduplicate, redact personal details, and package relevant text with neighboring provisions. Preserve source date and the corpus version. Flag ambiguous citation mappings rather than guessing.
2. **Use published legal answers where their provenance is verifiable.** Begin with questions whose attributed legal answers explicitly cite identifiable provisions in Dhara's corpus. Record the exact source passage supporting each mapping. An answer mentioning only an Act supports an Act-level citation target, not an invented section target. A missing citation does not establish unanswerability. Check permissions/release terms independently of website accessibility.
3. **Seek bounded legal collaboration.** A Bangladesh law faculty member or practitioner with relevant subject expertise should define/review the relevance rules and check a small scored evaluation subset. A trained law student can prepare first-pass labels and evidence packets, with the qualified collaborator handling substantive uncertainty and final legal review. Start with a small pilot to measure actual time and feasibility; choose the final size after that pilot. No fixed fee, reviewer availability, or minimum publishable count is established here.
4. **Separate types of review.** All items scored as an expert-reviewed test set must receive the described review. A second qualified reviewer should independently label an overlapping sample before seeing the first labels or published answers, where feasible; record disagreements before adjudication. If only one legal reviewer is available, report single-expert review and do not invent inter-expert reliability. ML authors can separately verify extraction accuracy. Auditing a sample does not make the remaining collection expert-verified.
5. **Make the judgments manageable.** Provide the full question, attributed answer, exact cited text, dates and statutory context. Present pooled candidates from several systems without model names or scores, and allow reviewers to search beyond the pool and add provisions. Record whether a provision supplies direct support, contextual support, is irrelevant, or cannot be resolved. Do not equate an unjudged candidate with a legal negative.
6. **Freeze the scored subset before final model selection.** Keep reviewed test labels outside training, mining, prompt examples and threshold tuning; document legacy exposure. A small reviewed set estimates performance only for its declared sampling frame, with correspondingly limited precision and scope.

## If no legal collaborator is available

Use an explicitly narrower **citation-grounded/silver retrieval study**: measure recovery of provisions explicitly cited in published attributed legal answers, while treating uncited provisions as unjudged rather than necessarily irrelevant. This is a recover-the-source-citation task, not evidence of exhaustive legal relevance or correct advice. Separate training labels generated by models from independently sourced evaluation references. Existing inferred labels remain provisional.

Alternatively, evaluate a methodological question using a suitable already-reviewed benchmark, or pursue the official general-domain BLP shared task as a separate project. These alternatives change the contribution and need their own novelty and rule checks; none guarantees acceptance.

For Dhara, if the available answer sources lack explicit citations and no qualified reviewer is available, a new legally correct citizen-to-provision gold benchmark is not presently supportable. Better models or agreement between multiple LLMs do not remove that constraint. An LLM may propose candidates, identify textual citation strings or draft explanations, but those outputs are annotation assistance rather than an independent legal reference.

## What remains unverified

- How many existing Dhara questions have original, explicit, attributable section-level citations. The source inventory in [question-sources.md](question-sources.md) documents advice formats, not a complete citation-coverage audit.
- Availability, subject coverage and time commitment of a Bangladesh legal reviewer; no one has been contacted.
- Permission to redistribute source questions/answers and whether old advice aligns with the corpus snapshot.

Immediate work: inventory explicit citation coverage and prepare a small evidence packet for a prospective legal collaborator. Do not commission hundreds of new non-expert legal labels under the previous pilot assumption.
