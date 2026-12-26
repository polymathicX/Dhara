# Dhara research plan for BLP 2027

**Version 3, 25 December 2026. Proposed by Sarwad. Sorup and Sifat: agree or object by 28 December.** Look first at the rule change in [section 7](#7-rules).

Version 2 planned a controlled study of how questions are worded. Experiments run since then gave a stronger and better supported result, so the paper has a new centre. [Section 8](#8-what-happens-to-the-version-2-work) says what happens to the version 2 work. The venue, the dates and the three roles are unchanged.

Every number below is a row of [`demand_study_v1.csv`](../../results/tables/demand_study_v1.csv), which names the run it comes from. Scores are Hit@10 unless stated, and intervals are 95%. All results are exploratory until the test in [section 4.1](#41-one-confirmatory-test).

## 1. The paper

**Working title.** *Someone Has Asked This Before: Adapting Bangla Statute Retrieval with a Few Dozen Answered Questions*

**Research question.** When a statute retriever learns from answered questions, does it learn to turn everyday language into law, or mostly which sections people need?

We distinguish two empirical signals. Earlier answers provide examples of everyday wording and labels for sections that recur in later questions. The paired removal experiment changes which training examples are available for the same evaluation question. The wording-by-section experiment changes those two properties separately at a fixed training budget.

**The argument.**

1. **New questions need old sections.** In four collections, from Bangladesh, India, China and Belgium, 72% to 99% of the test questions need a section of law that already answered a training question.
2. **So a small adapter is enough.** The document index and the encoder stay frozen. The adapter looks at similar questions that somebody has answered, moves the new question the way they had to move, and lets their answers vote. It needs no GPU: 400 questions are fitted in a fraction of a second on a laptop. On Dhara it raises Hit@10 from 0.354 to 0.792.
3. **The adapter depends strongly on same-section examples.** We keep the evaluation question fixed and remove its same-section training questions. The gain falls to a small positive or a negative value in all four collections. Removing similar questions on other sections preserves much more of the gain. The control matches the number removed when enough other-section questions are available. Repeated questions explain little of the gain on Dhara, ILSIC and STARD. On BSARD, where many questions are variants of one another, the strictest filter leaves a little more than half of it.
4. **This explains what synthetic questions lack.** They are usually about other sections than the ones people ask about. When we vary the sections and the wording separately, the sections matter more when there are few questions. With 2,000 the order depends on the learner. On the Indian data citizen wording is also worth more when the questions are about the sections citizens ask about. With 400 questions about other sections it adds almost nothing.
5. **A team with little money can use this.** With 25 answered questions the adapter reaches 0.604, with 50 it reaches 0.670. Synthetic questions help too, if they are about sections that people ask about.
6. **There is a clear limit.** For a section or an Act that nobody has asked about, the adapter does not help, and it can hide the right answer.

![Gain with and without questions about the same section](figures/answered_before.png)

*Gain of the adapter over the frozen retriever, for the same test questions with three training sets. Blue and orange remove equally many training questions. The last line of the labels is the share of test questions whose section was answered before.*

**Why it matters for Bangla.** Teams that build legal or government search in Bangla rarely have a GPU or many lawyers. The advice is concrete: collect real questions first, have a few dozen answered, and generate training questions only for the sections that came up.

**What we do not claim.** The adapter is kernel ridge regression, which is old, and others have published small adapters for frozen encoders. A fixed-list baseline is not new either. We do not show that citizens get better legal help. The 480 questions come from newspapers and a legal website, so they do not represent all citizens.

## 2. Evidence so far

### Four collections

| Test questions | Section answered before | Frozen retriever | Vote of the nearest answered questions | Adapter | Gain, similar questions on other sections removed | Gain, questions on the same section removed |
|---|---|---|---|---|---|---|
| Dhara, Bangla, 480 | 88% | 0.354 | 0.725 | **0.790** | +0.533 | −0.060 [−0.096, −0.024] |
| ILSIC, India, 836 | 99% | 0.353 | 0.761 | **0.793** | +0.518 | −0.280 [−0.311, −0.249] |
| STARD, China, 1,543 | 72% | 0.625 | 0.740 | **0.807** | +0.260 | +0.020 [0.001, 0.039] |
| BSARD, Belgium, 222 | 92% | 0.356 | 0.748 | **0.811** | +0.554 | −0.029 [−0.108, 0.049] |

The last two columns cover the test questions that have at least one training question about the same section. Compare each row only with itself, because the encoders differ. GPU job 2 will use one encoder everywhere.

Three details matter for the text of the paper:

- The settings in this table suit ordinary questions, where strong votes pay off. With the default settings the last column is +0.024, −0.223, −0.192 and −0.118, so the conclusion is the same.
- Moving the question without letting answers vote generalises a little. Without the same section it keeps +0.057 of +0.386 on Dhara, +0.061 of +0.178 on STARD and +0.162 of +0.480 on BSARD, and it loses 0.121 on ILSIC. So write "at most a third is left", not "nothing is learned".
- Near copies of a question are rare, except on BSARD ([run](../../results/runs/close_questions_removed_v1.json)). Only 2.5% of the test questions on Dhara, 1.6% on ILSIC and 9.5% on STARD share a longer phrase with a training question (text overlap of 0.2 or more), and without those training questions the gain moves by less than 0.005. Rewording could hide a repeated question, so we also removed the five closest training questions of every test question, whatever their section. Over all test questions the gain is then +0.421 instead of +0.435 on Dhara, +0.426 instead of +0.440 on ILSIC, +0.122 instead of +0.182 on STARD and +0.333 instead of +0.455 on BSARD. On BSARD 86% of the test questions have a near copy, and +0.293 is left without them. **Quote this number for BSARD**, because copies remain after removing only the five closest ([audit](../../results/runs/method_audit_sifat_v1.json)). A stricter filter removes every training question that shares 30% of the shorter text and leaves +0.248 [0.171, 0.320] on BSARD, +0.438 on Dhara, +0.435 on ILSIC and +0.175 on STARD. Its questions were edited by jurists, and many are variants of one question, for example about a short and a long lease.

We chose the form of the adapter on Dhara, on 95 development articles and on ILSIC. STARD and BSARD were only used to test it.

### Against published results

The split and the metrics are those of the papers. For STARD we drew our own five folds, because the paper does not publish them. Our encoder is the small multilingual-e5, never fine-tuned.

| | Best published | Vote of the nearest questions | Adapter |
|---|---|---|---|
| BSARD, mean average precision | 0.471 ([G-DSR](https://aclanthology.org/2023.eacl-main.203)) | 0.571 | **0.638** [0.583, 0.692] |
| BSARD, Recall@100 | 0.849 ([CuSINeS](https://arxiv.org/abs/2404.00590)) | 0.777 | 0.883 [0.845, 0.919] |
| STARD, Recall@10 | 0.606 ([STARD](https://arxiv.org/abs/2406.15313)) | 0.628 | **0.699** [0.679, 0.719] |
| STARD, Recall@100 | **0.907** ([STARD](https://arxiv.org/abs/2406.15313)) | 0.821 | 0.876 [0.862, 0.890] |

So the adapter puts the right section higher in the list. Deep in the list it is no better: on BSARD the published recall lies inside our interval, and on STARD fine-tuning finds more. The BSARD papers we read do not report the vote of the nearest questions, which already beats their average precision.

BSARD has many similar questions. Without all training questions that have a cosine of 0.95 or more with the test question, average precision is 0.517 [0.462, 0.572] and Recall@100 is 0.828 [0.784, 0.870]. The published precision lies inside that interval, so the paper must show this check next to the main number.

### Sections or wording

![Effect of the sections and of the wording](figures/wording_or_demand.png)

*Effect on Hit@10 of asking about the sections citizens ask about, and of using their wording. Training sets have the same number of pairs. Thin lines are 95% intervals with settings chosen for each training set. Wide bars show the range over all 24 settings of the adapter.*

| Pairs in each training set | Sections | Wording | Difference |
|---|---|---|---|
| Dhara, 62 | +0.060 [0.034, 0.086] | +0.009 [−0.009, 0.026] | +0.051 [0.021, 0.082] |
| ILSIC, 400 | +0.191 [0.164, 0.217] | +0.043 [0.026, 0.060] | +0.148 [0.114, 0.180] |
| ILSIC, 2,000 | +0.137 [0.116, 0.158] | +0.104 [0.082, 0.126] | +0.033 [0.005, 0.062] |
| ILSIC, 400, no question used twice | +0.159 [0.133, 0.184] | +0.037 [0.020, 0.054] | +0.122 [0.093, 0.152] |
| ILSIC, 900, no question used twice | +0.100 [0.080, 0.121] | +0.056 [0.038, 0.074] | +0.044 [0.017, 0.071] |

**How to say it: sections matter more when there are few questions, and with 2,000 the order depends on the learner.** All 24 settings favour the sections on Dhara and on ILSIC with 400 pairs, but only 20 of 24 with 2,000. Sifat found that some cells with 2,000 pairs repeat their questions and ran the last two rows without repeats ([audit](../../results/runs/method_audit_sifat_v1.json)). At 900 pairs the default settings no longer separate the two effects (+0.018 [−0.012, 0.048]).

**Wording is worth more on the right sections.** This is what citizen wording adds, compared with synthetic wording, with settings chosen for each training set ([run](../../results/runs/audit_followup_v1.json)):

| Pairs in each training set | With the sections citizens ask about | With other sections | Difference | Settings with an interval above zero |
|---|---|---|---|---|
| ILSIC, 400 | +0.079 [0.058, 0.101] | +0.007 [−0.015, 0.029] | +0.073 [0.045, 0.099] | 24 of 24 |
| ILSIC, 2,000 | +0.122 [0.095, 0.148] | +0.087 [0.059, 0.115] | +0.035 [0.004, 0.066] | 24 of 24 |
| ILSIC, 400, no question used twice | +0.068 [0.048, 0.088] | +0.005 [−0.018, 0.029] | +0.064 [0.034, 0.091] | 24 of 24 |
| ILSIC, 900, no question used twice | +0.077 [0.055, 0.099] | +0.036 [0.012, 0.061] | +0.041 [0.011, 0.070] | 24 of 24 |
| Dhara, 62 | +0.013 [−0.005, 0.032] | +0.005 [−0.022, 0.030] | +0.008 [−0.020, 0.037] | 5 of 24 |

The difference holds at every setting on ILSIC, unlike the order of the two main effects. It is not shown for Bangla, where each training set has only 62 pairs. We looked for it after seeing the first results, so it is exploratory. Part of it is expected: a training question can only help test questions that need its section, however it is worded. That fits the main argument, but it means the result does not show a second, separate mechanism.

**Do not write that wording does not matter.** An early version of this experiment suggested that. The reason was a weak learner, together with wrong labels on some synthetic questions. The size of the wording effect depends on the learner and grows with the number of questions, so the paper shows all settings.

### Checks on the Bangla data

| Check | Result |
|---|---|
| Settings chosen inside the training folds | 0.792 against 0.354, difference +0.438 [0.385, 0.488]. nDCG@10 0.547 against 0.180 |
| Against simple controls | +0.269 [0.223, 0.316] over a fixed list of common sections, +0.094 [0.063, 0.125] over the frozen retriever plus popularity, +0.065 [0.035, 0.096] over the vote of the nearest questions |
| Each section counts the same | 0.606 against 0.361 |
| Sections with at most five questions | 0.507 against 0.359 |
| Answers shuffled among the training questions | The gain falls to +0.183 [0.130, 0.236] |
| Trained on one newspaper, tested on another | +0.457 [0.304, 0.600] and +0.280 [0.226, 0.336] |
| Trained on our paraphrases, tested on the original wording | +0.396 [0.344, 0.446] |
| Four other frozen indexes, including the served v6 model | +0.369 to +0.431 |
| 3,627 synthetic questions, almost all about sections nobody asked about | +0.013 [−0.017, 0.044] |
| 826 synthetic questions on topics chosen for citizens | +0.181 [0.134, 0.230] |
| Scored on sections that advocates printed themselves (55 questions) | +0.291 [0.164, 0.418] |
| First version of the adapter on the same 95 articles | Level with the final one: 0.516 against 0.500, difference −0.016 [−0.068, 0.037] in Hit@10 and +0.024 [0.002, 0.046] in nDCG@10 for the final version |
| 95 advocate articles that never supplied a question | +0.142 [0.068, 0.216]. For the 74% with a section answered before +0.200 [0.110, 0.294], for the others −0.020 [−0.093, 0.048] |
| No training question shares an Act with the test question | −0.073 [−0.107, −0.039] |

**Two details of the data and the metric.** Two reader questions were printed in two articles each, so both copies sit in different folds. The near-copy check removes them, and the gain on Dhara stays +0.435. Sections with equal scores share a rank, so nDCG and average precision of a single question can exceed 1. Counted strictly, no adapter number changes on the four collections or on the 95 articles, and some BSARD baselines fall by at most 0.005 ([audit](../../results/runs/method_audit_sifat_v1.json), [articles](../../results/runs/audit_followup_v1.json)). We keep the count and say so.

**One result explains an old puzzle.** The fine-tuned v6 model showed no gain in September. Its 72 test questions were chosen so that no section occurred in the training data. Our adapter gains nothing under that rule either.

**One weakness is ours.** On the sections that advocates printed, the fixed list does worse than the frozen retriever (−0.164 [−0.327, 0.018]). So part of the concentration in our 480 labels probably comes from how we labelled them. The adapter still gains on the advocates' labels, and that is why the confirmatory test uses them.

## 3. What is new

The [novelty matrix](BLP_2027_NOVELTY_MATRIX.md) has the details. The closest work:

| Study | What it shows | What it leaves to us |
|---|---|---|
| [Kucia and Gawlik, CIKM 2026](https://arxiv.org/abs/2609.14579) | Real users of a university system ask about few topics, and synthetic questions spread evenly. | They compare test sets. They train nothing, and they do not separate topic from wording. |
| [ILSIC, 2026](https://arxiv.org/abs/2602.00881) | Training on LLM-written lay questions did not help. The authors say these questions fail to capture lay language. | The questions were also about other sections. On the same data, in a retrieval setting, we find that this matters more. |
| [G-DSR](https://aclanthology.org/2023.eacl-main.203), [CuSINeS](https://arxiv.org/abs/2404.00590), [QABISAR](https://arxiv.org/abs/2412.00934), [STARD](https://arxiv.org/abs/2406.15313) | Better and better trained retrievers for BSARD and STARD. | How much of any gain comes from sections that already occurred in training. |
| [Murre, 2026](https://lexbound.ai/en/lab/research/beyond-bm25), [Wu et al., 2026](https://aclanthology.org/2026.findings-emnlp.2013/) | Study unseen relevant articles in Belgian statute retrieval and coverage of relevant statutes in a Chinese consultation graph. | Compare matched training conditions on the same evaluation questions and vary target distribution separately from citizen versus synthetic wording. |
| [Lewis et al., 2021](https://arxiv.org/abs/2008.02637), [Zhan et al., 2022](https://arxiv.org/abs/2204.11447) | Scores in question answering and web search depend on overlap between training and test. | Quantify how same-section examples and near copies affect the adapter in four collections, then test whether the effect extends to fine-tuning. |

## 4. What is left to do

### 4.1 One confirmatory test

One hundred LawyersClub Bangladesh articles are reserved. None supplied a project question and none has been scored. The label of an article is the set of sections the advocate printed in it, so nobody has to judge relevance and no lawyer has to be hired. The protocol is [`blp_demand_study_v1.json`](../../configs/blp_demand_study_v1.json).

1. A person confirms that each printed citation was matched to the right Act and section. There are 294 yes-or-no answers.
2. The team agrees on the settings and sets `method_locked` to `true`.
3. `python scripts/102_score_reserved_articles.py --part reserved --run-id demand_confirmatory_v1` runs once. We report the result whatever it is.

There is one primary comparison: the adapter against the frozen retriever. If the reserved articles behave like the development articles, the test succeeds with a probability of 98 in 100. If the true gain is only 0.10, it is 82 in 100. The planned secondary analysis asks whether the gain again comes only from sections that were answered before.

### 4.2 GPU jobs

[`GPU_JOBS.md`](GPU_JOBS.md) lists the planned jobs. The first repeats the section-by-wording experiment with a fine-tuned query encoder. The next compares fine-tuning with and without same-section training exposure on the same questions, at matched training budgets. These are exploratory legacy cross-validation diagnostics, conditional on team agreement under section 7. `bash scripts/run_gpu_jobs.sh` runs the jobs in order and can be restarted.

### 4.3 Optional: questions from after the corpus was frozen

If time allows, Sorup collects 40 to 60 reader questions published after 22 August 2026 whose reply prints a section. They would show how many questions of 2026 need a section that the older questions already needed. Follow the scraping rules in [CLAUDE.md](../../CLAUDE.md), and keep the original text private.

## 5. Who does what

| Person | Work | Estimated effort |
|---|---|---|
| **Sorup** | Answer `same_citation_y_n` for the 294 reserved rows, then the 124 legacy rows, of `data/interim/advocate_citation_review_v1.csv` (private, sent by Sarwad). Read 50 questions from GPU job 5. Write the data section. | About 2 hours of checking, then writing |
| **Sifat** | Done on 26 December: reruns, independent recomputation and method audit. Rerun [script 114](../../scripts/114_audit_followup.py). Answer 60 of Sorup's rows blind, for agreement. Write the results section. | Writing |
| **Sarwad** | GPU jobs, method lock, novelty recheck, introduction, method and related work. | The rest |

A result goes into the paper only after a teammate has rerun it. Details are in the [workstreams](HANDOFF.md).

## 6. Dates and gates

| Date | Gate |
|---|---|
| 28 December | All three agree on version 3, or say what is wrong with it |
| **4 January** | Citation check. Sifat's reruns are done and match. Aim to complete GPU jobs 1 and 1b. If GPU evidence is missing or differs from the adapter results, keep the claims scoped to the adapter |
| 11 January | GPU jobs 2 to 6, or a decision to leave them out. Expand the [working introduction and removal section](BLP_2027_MANUSCRIPT_DRAFT.md) into a full draft of sections 1 to 4 |
| **18 January** | Latest date for the method lock and the single confirmatory run. Do it earlier if the 4 January items are finished |
| 1 February | Complete draft. Every number traced to a run |
| **7 February** | Text frozen. Novelty search repeated |
| 12 February | Internal submission |
| 15 February, 23:59 AoE | Official deadline (16 February, 17:59 in Bangladesh) |

Submit a full paper of up to eight pages if the confirmatory test and GPU job 1 support the story. Otherwise submit a short paper of four pages on the removal experiment and the Bangla data. Acceptance is the reviewers' decision, and nobody can promise it. The rules of the venue are in [the requirements page](blp-2027-official-requirements.md). Review is double-blind, so the submitted PDF must not link to this repository.

## 7. Rules

- **This plan changes a rule.** `CLAUDE.md` and `CONTEXT.md` say that gold questions are never trained on. Version 3 uses the 480 legacy questions as **training data**, scored only by cross-validation over source cases. They were scored many times before, and v6 was already trained on 408 of them, so they could no longer serve as a clean test. After this they can never be one. All three must agree. If anyone objects, the September rule stays, and the paper loses the Dhara half of every experiment.
- The 100 reserved articles are scored once, after the lock.
- Every comparison has an interval. Every number has a run in `results/runs/`.
- Always show the fixed list and the vote of the nearest questions next to the adapter.
- Newspaper text stays in `data/interim/` and is never committed.
- Disclose AI help in the paper. Do not add an AI co-author to commits.

## 8. What happens to the version 2 work

The pilots stay. They showed that a citizen's story carries signal, that naming the legal issue helps and that a wrong issue hurts. They fit the new account: a story does not tell the retriever which section it belongs to, and answered questions teach it. They become one paragraph of motivation.

The paired rewriting study (C0 to C3, CF, E0) is **no longer required**. It needs about 26 hours of careful review for a smaller result. Sorup should not start on it. The runner, the tests and the 88 reserved exam questions stay untouched in case we need them later. The full version 2 plan is in Git: `git show 915c181:docs/research/BLP_2027_TEAM_PLAN.md`.

## 9. What a reviewer will ask

| Question | Answer |
|---|---|
| Of course training on the same sections helps. Is that not obvious? | The direction is. The size is not: without them the gain of the adapter is gone, in four countries. Murre reports weak gains on unseen articles for BSARD, but compares different questions, while we keep the question and change its training set. Less expected is that citizen wording adds almost nothing on the Indian data when 400 training questions are about other sections. GPU job 1b tests whether a fine-tuned encoder depends on seen sections as much. |
| Is this only near-duplicate questions? | No. Near copies are rare on Dhara, ILSIC and STARD, and the gain does not need them. Without the five closest training questions Dhara and ILSIC lose less than 0.015 of their gain, STARD keeps two thirds. BSARD does have many variants of one question, and the strictest filter leaves +0.248 of +0.455 there. On BSARD the average precision is still 0.517 without all training questions of cosine 0.95 or more, about as good as the best published retriever. On Dhara, folds keep a source case together and the gain holds between newspapers. |
| The method is old. | Yes. The contribution is when it works, the comparison with synthetic questions, and the Bangla data. An old method that ranks better than trained retrievers on their own benchmark is worth knowing. |
| Is your label distribution real? | Only partly, and we say so. The gain remains on sections printed by advocates and on articles we never labelled. |
| Were the 480 questions reused? | Yes, many times. That is why the main Bangla claim rests on 100 articles that nobody has scored. |
| Are your synthetic questions just bad? | ILSIC uses the authors' own GPT-4o-mini rewrites, and the sections matter more there too when there are few questions. GPU job 5 adds a stronger writer for Bangla. |
| What about sections nobody has asked about? | The adapter does not help there and can harm. We show it in every table. A system should show the plain results as well. |
| Why not ask an LLM? | GPU job 6 measures that. |

## 10. Outline of the paper

1. Introduction: a new question usually needs an old section.
2. Related work: lay legal retrieval, synthetic training data, overlap between training and test.
3. Data: corpus, 480 questions, advocate articles, three public benchmarks, and how each was labelled.
4. The adapter, and two controls that a paper on this task should always report.
5. How often sections come up again, and what happens when we remove them.
6. What synthetic questions lack: sections or wording, with the adapter and with fine-tuning.
7. Bangla in detail: learning curve, transfer between sources, the confirmatory test.
8. Limitations and ethics: label bias, newspaper readers, sections never asked about, no legal advice, weak abstention.
