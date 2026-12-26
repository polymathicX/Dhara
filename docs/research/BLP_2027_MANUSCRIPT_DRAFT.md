# Someone Has Asked This Before

*Working draft for the research team, 27 December 2026. This draft covers the introduction, the closest related work, the method, the section-exposure experiment, the experiment on sections and wording, and the limitations. Sorup writes the data section and Sifat the final results section. The results below are exploratory. See the [claim register](blp-2027-claims.md) for exact run IDs and publication limits.*

## Introduction

People looking for a statute often describe what happened in their own words. A Bangla question may need to retrieve a provision written in either Bangla or English, and the provision may use terms quite different from those in the question. Knowing which legal issue a question describes can help a system find the provision. Previous answered questions can also help in a more direct way, by pointing to provisions that people repeatedly need. These two sources of improvement have different consequences when a person asks about a section that has never appeared in the training questions.

We ask what a statute retriever learns from answered questions. Does it improve at mapping everyday descriptions to legal provisions, and how much of its gain depends on having seen questions about the same provision? Prior work finds that user questions concentrate on fewer sources than synthetic questions, and that retrieving relevant legislation is harder when the target falls outside the coverage of earlier data. A comparison of naturally occurring seen and unseen questions can mix section exposure with differences in question difficulty. A comparison of real and synthetic queries can likewise mix wording with the distribution of reference provisions. We use paired comparisons to separate these effects within the evaluated collections. [Kucia and Gawlik](https://arxiv.org/abs/2609.14579), [Murre](https://lexbound.ai/en/lab/research/beyond-bm25), [Wu et al.](https://aclanthology.org/2026.findings-emnlp.2013/)

We study provision retrieval for Bangla citizen questions and compare the same diagnostics on three additional legal retrieval datasets. We measure how often earlier answered questions cover evaluation targets, hold each evaluation question fixed when removing earlier questions, and vary the provision distribution and wording source of training pairs. We use a small adapter and simpler controls to measure where the gain comes from. A separate development rehearsal uses references printed by advocates, providing a check with labels from a different process. [Answered-before run](../../results/runs/answered_before_v1.json), [Removal run](../../results/runs/same_section_removed_v1.json), [Wording and section run](../../results/runs/wording_or_demand_v3.json), [Article rehearsal](../../results/runs/demand_rehearsal_v2.json)

## Closest related work

STARD and BSARD study retrieval of statutes that support lay questions. ILSIC compares lay legal information needs with training examples derived from cases, including synthetically rewritten questions. Those benchmarks make it possible to ask how much a training signal transfers across sources. We use them to frame a narrower question about section exposure and target matching, with evaluation at provision granularity. [STARD](https://aclanthology.org/2024.findings-emnlp.625/), [BSARD](https://aclanthology.org/2022.acl-long.468/), [ILSIC](https://arxiv.org/abs/2602.00881)

Murre studies train–test overlap and training-query similarity in Belgian statute retrieval. Wu et al. study a graph built from previous court cases and find that its retrieval contribution differs with whether a relevant statute is represented in the graph. We build on those distinctions with an intervention on training examples for the same test question, including removal of a similar set of questions about other sections. We also test the section distribution and wording of synthetic training questions independently at matched budgets. The [novelty matrix](BLP_2027_NOVELTY_MATRIX.md) records the remaining verification boundaries. [Murre](https://lexbound.ai/en/lab/research/beyond-bm25), [Wu et al.](https://aclanthology.org/2026.findings-emnlp.2013/)

## Method

### Task and metrics

Given a question, a system ranks the sections of a fixed statute corpus. A long section is stored as several chunks, and its score is that of its best chunk. We report Hit@10, the share of questions with at least one designated section among the first ten, and nDCG@10. For comparison with published work we also report the metrics of the original papers. Sections with equal scores share a rank, as in our frozen runs. When every rank is given out once instead, no score of the adapter changes, and the baselines on BSARD fall by at most 0.005. [Scoring](../../src/dhara/provision_eval.py), [Audit](../../results/runs/method_audit_sifat_v1.json)

### Adapter

The document index and the question encoder stay frozen. Let the rows of $Q$ be the unit vectors of the $n$ answered questions and let row $i$ of $T$ be the unit mean vector of the sections that answered question $i$. $Y$ is the $n \times m$ matrix that marks which of the $m$ answered sections belong to which question. For a new question vector $q$, kernel ridge regression gives one weight per answered question:

$$a = k(q, Q)\,\bigl(k(Q, Q) + rI\bigr)^{-1}, \qquad k(x, y) = \exp\!\left(-\frac{1 - x \cdot y}{w\,\mu}\right),$$

where $\mu$ is the median cosine distance between answered questions, so that one width $w$ suits different encoders. The weights are used twice. The question *moves* the way similar questions had to move to reach their answers, $q' \propto q + a(T - Q)$. The answers of similar questions *vote*, which adds $v \max(0, aY)$ to the scores of those sections. The parameters are the ridge $r$, the width $w$ and the vote strength $v$. The move can in principle help with sections that never answered a question. The votes cannot. Reporting the move alone therefore separates part of what is learned about language from what is remembered about sections. [Implementation](../../src/dhara/adapter.py)

Kernel ridge regression is old, and small adapters for frozen encoders have been published before. We use it because it is fitted in closed form, runs without a GPU, and lets us remove any training question exactly, without retraining an encoder for every test question.

### Controls

Three controls separate the adapter from simpler explanations. A *fixed list* returns the sections that answered most training questions and never reads the new question. *Popularity* adds a bonus for common sections to the frozen retriever. The *nearest-question vote* returns the sections of the most similar answered questions. On the Bangla questions they reach 0.523, 0.698 and 0.727 Hit@10, against 0.354 for the frozen retriever and 0.792 for the adapter, so a large part of the gain is available without the adapter. [Adapter run](../../results/runs/answered_question_adapter_v2.json)

### Statistics

All comparisons are paired by question. Intervals are 95% percentile bootstrap intervals over source cases for Dhara and over questions elsewhere. Where training sets are drawn at random, we draw ten and resample them as well. In simulations with the real case sizes these intervals covered the true value in 93% to 95.5% of 1,000 repetitions. Settings are chosen by cross-validation inside the training questions. Replacing the test part by noise did not change any of the 19 choices we tested. A second author reran the main experiments on another machine and recomputed the removal result on BSARD and the comparison on advocate articles with separate code. [Audit](../../results/runs/method_audit_sifat_v1.json), [Rerun comparison](../../results/runs/rerun_comparison_sifat_v1.json), [Recomputation](../../results/runs/independent_recompute_sifat_v1.json)

## Section exposure experiment

### Paired removal

For each evaluation question with an overlapping training reference, we remove training questions that share any designated provision with it. We compare with removing random or textually similar questions that do not share a provision, holding the evaluation question fixed. The control matches the number removed where the pool is large enough and otherwise removes all available other-section examples. A separate sensitivity analysis removes close question copies by lexical overlap and nearest neighbours by embedding similarity. We report paired differences and intervals resampling source cases for Dhara and questions in the other collections. [Removal script](../../scripts/108_same_section_removed.py), [Near-copy script](../../scripts/109_close_questions_removed.py)

Across the four collections, 72% to 99% of evaluation questions have at least one designated provision already seen in training. Under the adapter settings chosen for ordinary retrieval, excluding same-section questions leaves a gain between −0.280 and +0.020 Hit@10 across the four collections. Removing nearby questions about other sections leaves larger gains in the same evaluations. The movement-only adapter keeps at most about a third of its gain. Repeated questions explain little of the gain on Dhara, ILSIC and STARD: without training questions that share 30% of the shorter text the gain is +0.438, +0.435 and +0.175, compared with +0.435, +0.440 and +0.182. BSARD contains many variants of the same question, and there the gain falls from +0.455 to +0.248 [0.171, 0.320]. These observations support a contribution from repeated section needs under this adapter and protocol. [Coverage](../../results/runs/answered_before_v1.json), [Paired differences](../../results/runs/same_section_removed_v1.json), [Near-copy sensitivity](../../results/runs/close_questions_removed_v1.json), [Stricter filter](../../results/runs/method_audit_sifat_v1.json)

## Sections and wording

Synthetic training questions differ from real ones in two ways at once. They are worded differently, and they are about other sections. We vary the two separately. Each training set takes its sections either from the questions citizens asked or from another source, and its wording either from citizens or from a language model. All four sets have the same number of question–section pairs, on Dhara on average (57 to 68 per draw). On Dhara the other source is every asked section once, so only the frequencies differ. On ILSIC it is the statutes of court cases, and the synthetic questions are the rewrites published by its authors.

| Pairs in each training set | Effect of the sections | Effect of the wording | Difference |
|---|---|---|---|
| Dhara, 62 | +0.060 [0.034, 0.086] | +0.009 [−0.009, 0.026] | +0.051 [0.021, 0.082] |
| ILSIC, 400 | +0.191 [0.164, 0.217] | +0.043 [0.026, 0.060] | +0.148 [0.114, 0.180] |
| ILSIC, 2,000 | +0.137 [0.116, 0.158] | +0.104 [0.082, 0.126] | +0.033 [0.005, 0.062] |

With few questions the sections matter more, at all 24 settings of the adapter. With 2,000 pairs the order depends on the learner: 20 of the 24 settings favour the sections. Some training sets with 2,000 pairs repeat questions. Without any repeats the difference is +0.122 [0.093, 0.152] at 400 pairs and +0.044 [0.017, 0.071] at 900. [Run](../../results/runs/wording_or_demand_v3.json), [Without repeats](../../results/runs/method_audit_sifat_v1.json)

The two factors also depend on each other. On ILSIC with 400 pairs, citizen wording adds +0.079 [0.058, 0.101] when the questions are about the sections citizens ask about and +0.007 [−0.015, 0.029] when they are about the statutes of court cases. The difference is +0.073 [0.045, 0.099]. It is smaller with 2,000 pairs (+0.035 [0.004, 0.066]), and it stays above zero at every setting and without repeated questions. So with few questions, better wording is of little use here if they are about the wrong sections. On Dhara, with 62 pairs, we cannot show this pattern (+0.008 [−0.020, 0.037]). We looked for it after seeing the main effects, and part of it is expected, because a training question can only help test questions that need its section. [Follow-up run](../../results/runs/audit_followup_v1.json)

## Planned fine-tuning and held evaluation

To test the contribution of same-section supervision when training the encoder, we prepared a second comparison on the legacy Bangla folds. Both arms exclude cross-fold lexical near copies. The disjoint arm excludes any training question with a designated provision in the held fold. The exposure arm replaces a subset of those training rows with same-section rows, stratified by the number of assigned provisions per question. The encoder, test questions, frozen document index and training budget are held fixed. The 200-update Hit@10 comparison uses the encoders' rankings without answer votes. This is a matched intervention on available examples, with remaining differences in question content and limited within-collection inference. [Protocol and design audit](GPU_JOBS.md#matched-section-exposure-in-job-1b)

The separate confirmatory comparison is planned on reserved advocate articles. It measures recovery of printed citations under one fixed comparison after citation checking and method lock. The article input and citation references support a narrower claim than answering a citizen's legal question. The confirmatory results and the encoder fine-tuning results are pending. [Confirmatory protocol](../../configs/blp_demand_study_v1.json)

## Limitations

- The Bangla questions come from newspaper columns and one legal website. They do not represent all citizens, and our labels are more concentrated than the sections advocates cite.
- We label the relevant sections ourselves. Of the 55 questions with a citation printed by an advocate, 36 share a section with our label.
- The 480 Bangla questions were scored many times before this study and are used here as training data under cross-validation. All results on them are exploratory.
- We chose the form of the adapter after looking at the Bangla questions, 95 development articles and ILSIC. On those articles an earlier version does as well (0.516 against 0.500 Hit@10).
- The removal and wording results are shown for one family of closed-form learners. The adapter reuses earlier answers by design, so they do not yet say what a fine-tuned encoder learns.
- For sections or Acts nobody has asked about, the adapter does not help and can hide the right answer. A deployed system should show the plain results as well.
- The system finds statutes. It does not give legal advice, and we did not measure whether people are better off with it.

## Claim checks before submission

| Claim | Evidence and limit |
|---|---|
| Earlier same-section questions contribute to the adapter's gain. | Exploratory paired removal across four collections, with censoring of the count-matched control in small pools and the near-copy sensitivity reported. |
| Training section distribution and query wording are distinct factors. | Factorial analysis with matched budget in the two evaluated datasets. Write that sections matter more with few questions, and that the order depends on the learner with 2,000. Mention the less conclusive comparison on the development articles. |
| Citizen wording helps more on the sections citizens ask about. | ILSIC only, found after the main analysis. Not shown on Dhara. |
| The effect transfers to fine-tuning. | Pending GPU experiment. Report the estimate and uncertainty before making this claim. |
| The gain replicates with a different citation-label source. | Existing development rehearsal only. Confirmatory claim depends on the locked test and independent reproduction. |
| Novelty resides in the matched manipulation and empirical evidence. | Prior work already measures section overlap, query similarity and coverage-dependent retrieval. Refresh the search before submission. |
