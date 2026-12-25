# Someone Has Asked This Before

*Working draft for the research team, 26 December 2026. This draft covers the introduction, the closest related work and the section-exposure experiment. The results below are exploratory. See the [claim register](blp-2027-claims.md) for exact run IDs and publication limits.*

## Introduction

People looking for a statute often describe what happened in their own words. A Bangla question may need to retrieve a provision written in either Bangla or English, and the provision may use terms quite different from those in the question. Knowing which legal issue a question describes can help a system find the provision. Previous answered questions can also help in a more direct way, by pointing to provisions that people repeatedly need. These two sources of improvement have different consequences when a person asks about a section that has never appeared in the training questions.

We ask what a statute retriever learns from answered questions. Does it improve at mapping everyday descriptions to legal provisions, and how much of its gain depends on having seen questions about the same provision? Prior work finds that user questions concentrate on fewer sources than synthetic questions, and that retrieving relevant legislation is harder when the target falls outside the coverage of earlier data. A comparison of naturally occurring seen and unseen questions can mix section exposure with differences in question difficulty. A comparison of real and synthetic queries can likewise mix wording with the distribution of reference provisions. We use paired comparisons to separate these effects within the evaluated collections. [Kucia and Gawlik](https://arxiv.org/abs/2609.14579), [Murre](https://lexbound.ai/en/lab/research/beyond-bm25), [Wu et al.](https://aclanthology.org/2026.findings-emnlp.2013/)

We study provision retrieval for Bangla citizen questions and compare the same diagnostics on three additional legal retrieval datasets. We measure how often earlier answered questions cover evaluation targets, hold each evaluation question fixed when removing earlier questions, and vary the provision distribution and wording source of training pairs. We use a small adapter and simpler controls to measure where the gain comes from. A separate development rehearsal uses references printed by advocates, providing a check with labels from a different process. [Answered-before run](../../results/runs/answered_before_v1.json), [Removal run](../../results/runs/same_section_removed_v1.json), [Wording and section run](../../results/runs/wording_or_demand_v3.json), [Article rehearsal](../../results/runs/demand_rehearsal_v2.json)

## Closest related work

STARD and BSARD study retrieval of statutes that support lay questions. ILSIC compares lay legal information needs with training examples derived from cases, including synthetically rewritten questions. Those benchmarks make it possible to ask how much a training signal transfers across sources. We use them to frame a narrower question about section exposure and target matching, with evaluation at provision granularity. [STARD](https://aclanthology.org/2024.findings-emnlp.625/), [BSARD](https://aclanthology.org/2022.acl-long.468/), [ILSIC](https://arxiv.org/abs/2602.00881)

Murre studies train–test overlap and training-query similarity in Belgian statute retrieval. Wu et al. study a graph built from previous court cases and find that its retrieval contribution differs with whether a relevant statute is represented in the graph. We build on those distinctions with an intervention on training examples for the same test question, including removal of a similar set of questions about other sections. We also test the section distribution and wording of synthetic training questions independently at matched budgets. The [novelty matrix](BLP_2027_NOVELTY_MATRIX.md) records the remaining verification boundaries. [Murre](https://lexbound.ai/en/lab/research/beyond-bm25), [Wu et al.](https://aclanthology.org/2026.findings-emnlp.2013/)

## Section exposure experiment

### Adapter and controls

The adapter uses a frozen question encoder and provision index. It fits question-vector adjustments toward the designated provisions of previous answered questions and can also add scores to those provisions through an answer-vote term. We compare it with the frozen index, scores based on the frequencies of training provisions, and votes from nearby answered questions. A version with only the query-vector adjustment shows how much gain survives when answer votes are omitted. In the exploratory Bangla evaluation, questions from the same source case stay together in cross-validation. The earlier labels and model-development exposure limit this evaluation to exploratory evidence. [Method](../../src/dhara/adapter.py), [Adapter run](../../results/runs/answered_question_adapter_v2.json)

### Paired removal

For each evaluation question with an overlapping training reference, we remove training questions that share any designated provision with it. We compare with removing random or textually similar questions that do not share a provision, holding the evaluation question fixed. The control matches the number removed where the pool is large enough and otherwise removes all available other-section examples. A separate sensitivity analysis removes close question copies by lexical overlap and nearest neighbours by embedding similarity. We report paired differences and intervals resampling source cases for Dhara and questions in the other collections. [Removal script](../../scripts/108_same_section_removed.py), [Near-copy script](../../scripts/109_close_questions_removed.py)

Across the four collections, 72% to 99% of evaluation questions have at least one designated provision already seen in training. Under the adapter settings chosen for ordinary retrieval, excluding same-section questions leaves a gain between −0.280 and +0.020 Hit@10 across the four collections. Removing nearby questions about other sections leaves larger gains in the same evaluations. The movement-only adapter retains some benefit in several collections, and removing close questions has a larger effect on BSARD than on the other collections. These observations support a contribution from repeated section needs under this adapter and protocol. [Coverage](../../results/runs/answered_before_v1.json), [Paired differences](../../results/runs/same_section_removed_v1.json), [Near-copy sensitivity](../../results/runs/close_questions_removed_v1.json)

### Planned fine-tuning and held evaluation

To test the contribution of same-section supervision when training the encoder, we prepared a second comparison on the legacy Bangla folds. Both arms exclude cross-fold lexical near copies. The disjoint arm excludes any training question with a designated provision in the held fold. The exposure arm replaces a subset of those training rows with same-section rows, stratified by the number of assigned provisions per question. The encoder, test questions, frozen document index and training budget are held fixed. The 200-update Hit@10 comparison uses the encoders' rankings without answer votes. This is a matched intervention on available examples, with remaining differences in question content and limited within-collection inference. [Protocol and design audit](GPU_JOBS.md#matched-section-exposure-in-job-1b)

The separate confirmatory comparison is planned on reserved advocate articles. It measures recovery of printed citations under one fixed comparison after citation checking and method lock. The article input and citation references support a narrower claim than answering a citizen's legal question. The confirmatory results and the encoder fine-tuning results are pending. [Confirmatory protocol](../../configs/blp_demand_study_v1.json)

## Claim checks before submission

| Claim | Evidence and limit |
|---|---|
| Earlier same-section questions contribute to the adapter's gain. | Exploratory paired removal across four collections, with censoring of the count-matched control in small pools and the near-copy sensitivity reported. |
| Training section distribution and query wording are distinct factors. | Factorial analysis with matched budget in the two evaluated datasets. Report the wording effects and context, including the less conclusive development article comparison. |
| The effect transfers to fine-tuning. | Pending GPU experiment. Report the estimate and uncertainty before making this claim. |
| The gain replicates with a different citation-label source. | Existing development rehearsal only. Confirmatory claim depends on the locked test and independent reproduction. |
| Novelty resides in the matched manipulation and empirical evidence. | Prior work already measures section overlap, query similarity and coverage-dependent retrieval. Refresh the search before submission. |
