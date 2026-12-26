# Claims and evidence for the BLP 2027 paper

Updated 25 December 2026 for [plan version 3](BLP_2027_TEAM_PLAN.md). Use this sheet to decide what the paper may say. A claim goes into the paper only with its limit.

Working title: *Someone Has Asked This Before: Adapting Bangla Statute Retrieval with a Few Dozen Answered Questions*

## Main claims

All results are Hit@10 unless stated. They are exploratory, because the 480 questions were scored many times before and are used here for training under cross-validation. C17 is the only claim that will get a confirmatory test. The numbers are rows of [`demand_study_v1.csv`](../../results/tables/demand_study_v1.csv).

**26 December scope update.** Prior work already studies seen and unseen statute targets and retrieval with earlier legal evidence. The contribution under test is the same-question removal comparison and the matched manipulation of wording and target distribution. The [fine-tuning design audit](../../results/runs/finetune_section_design_v1.json) verifies the two matched arms before training. C13 and C16 remain scoped to the measured adapter experiments until GPU evidence is available. [Novelty matrix](BLP_2027_NOVELTY_MATRIX.md)

| ID | Claim | Evidence | Limit |
|---|---|---|---|
| C12 | A new question usually needs a section that already answered an earlier question. | [Four collections](../../results/runs/answered_before_v1.json): 88% of the test questions on Dhara, 99% on ILSIC, 72% on STARD, 92% on BSARD. | The share depends on how many questions were answered. With 100 of them it is 77%, 75%, 23% and 57%. A question counts as soon as *one* of its sections was answered before. |
| C13 | Answered questions help mainly because the section comes up again, not because similar texts are around. | [Removal run](../../results/runs/same_section_removed_v1.json): the same test questions, without their training questions about the same section, gain −0.060, −0.280, +0.020 and −0.029. Without equally many of the most similar questions about other sections they gain +0.533, +0.518, +0.260 and +0.554. With default settings the pattern is the same. Repeated questions are not the reason: [without the five closest training questions](../../results/runs/close_questions_removed_v1.json) the gain over all test questions is +0.421 of +0.435, +0.426 of +0.440, +0.122 of +0.182 and +0.333 of +0.455. | Shown with our adapter. Its first step alone, moving the question, keeps up to a third of its gain (+0.162 of +0.480 on BSARD), so do not write that nothing else is learned. BSARD has many near copies (86% of its test questions). Quote +0.293 of its +0.455 without them, and not the number for the five closest, which leaves copies in training. The strictest filter leaves +0.248 [0.171, 0.320] ([audit](../../results/runs/method_audit_sifat_v1.json)). One encoder for Dhara, another for ILSIC, a third for STARD and BSARD, until GPU job 2 is done. |
| C14 | A closed-form adapter on a frozen encoder ranks the right section higher than published trained retrievers. | [Comparison](../../results/runs/published_benchmarks_v1.json): BSARD average precision 0.638 [0.583, 0.692] against 0.471. STARD Recall@10 0.699 [0.679, 0.719] against 0.606. | **Only near the top of the list.** Recall@100 on BSARD (0.883 against 0.849) is within our interval, and on STARD it is lower (0.876 against 0.907). Our STARD folds differ from those of the paper. BSARD has many similar questions: without those of cosine 0.95 or more the average precision is 0.517 [0.462, 0.572], no longer clearly above the published value. |
| C15 | A few dozen answered questions adapt a frozen retriever to Bangla questions, without a GPU. | [Adapter run](../../results/runs/answered_question_adapter_v2.json): 0.354 to 0.604 with 25 questions, 0.670 with 50, and 0.792 with all training folds. | Simple controls get much of this. The vote of the nearest answered questions reaches 0.727, popularity alone 0.698, a fixed list 0.523. Always show them next to the adapter. |
| C16 | With few training questions, what synthetic ones lack most is the right sections. With 2,000 the order of sections and wording depends on the learner. | [Two-by-two run](../../results/runs/wording_or_demand_v3.json), sections minus wording: +0.051 [0.021, 0.082] on Dhara, +0.148 [0.114, 0.180] on ILSIC with 400 pairs, +0.033 [0.005, 0.062] with 2,000. [Without repeated questions](../../results/runs/method_audit_sifat_v1.json): +0.122 [0.093, 0.152] at 400 and +0.044 [0.017, 0.071] at 900. | **Never write that wording does not matter.** Its effect goes from +0.043 to +0.104 on ILSIC when the training set grows, and depends on the learner. Show the range over all 24 settings: sections matter more in 24 of 24 on Dhara and on ILSIC with 400 pairs, and in 20 of 24 with 2,000. At 900 pairs without repeats the default settings do not separate the two (+0.018 [−0.012, 0.048]). GPU job 1 must repeat the experiment with fine-tuning. On the advocate articles the difference is not clear (+0.017 [−0.008, 0.046]). |
| C17 | The gain holds for Bangla articles by advocates that never supplied a question. | [Rehearsal](../../results/runs/demand_rehearsal_v2.json) on 95 development articles: +0.142 [0.068, 0.216]. | Not confirmed until the 100 reserved articles are scored. The first version of the adapter does as well there (0.516 against 0.500), so do not say that the final form is better on articles. The query is an article title and opening, not a citizen's question. |
| C21 | On the Indian data, citizen wording helps more when the training questions are about the sections citizens ask about. | [Follow-up run](../../results/runs/audit_followup_v1.json), tuned settings: +0.079 against +0.007 with 400 pairs, difference +0.073 [0.045, 0.099], and +0.122 against +0.087 with 2,000, difference +0.035 [0.004, 0.066]. Without repeated questions +0.064 [0.034, 0.091] and +0.041 [0.011, 0.070]. The interval is above zero at all 24 settings in all four designs. | Not shown on Dhara (+0.008 [−0.020, 0.037], 5 of 24 settings). Found after seeing the first results. Partly expected, because a training question can only help test questions that need its section. One English encoder and one learner family. |
| C18 | The adapter does not help sections, or Acts, that nobody asked about, and can hide them. | Adapter run: no shared section +0.025 [−0.008, 0.059], no shared Act −0.073 [−0.107, −0.039]. Removal run on ILSIC −0.280. | How large the harm is depends on the votes. The Dhara numbers differ between the two runs (+0.025 and −0.060) because the first uses the default settings and the second the stronger votes chosen for ordinary questions. Without votes there is less harm (−0.025 [−0.060, 0.010] without a shared Act) and also less gain. |
| C19 | On questions from newspapers and forums, a list that ignores the question can beat a strong frozen retriever. | Dhara 0.523 against 0.354. ILSIC 0.507 against 0.353. | Not on STARD (0.090) or BSARD (0.032), so popularity is not the general explanation. C12 is. Part of it comes from our own labels: on sections printed by advocates the list does *worse* than the retriever (−0.164 [−0.327, 0.018]). |
| C20 | The missing gain of the fine-tuned v6 model is explained by its test split. | v6 was tested on 72 questions whose sections never occurred in training. The adapter gains nothing in that situation (C13). | An explanation that fits, not a proof. |

## Earlier observations

| ID | Claim | Status |
|---|---|---|
| C1 | We provide a set of citizen questions linked to provisions of Bangladeshi law. | Usable, with the size, the sources and the labelling described. Do not call the labels expert-verified. |
| C2 | Retrieval quality differs with the language of the relevant law. | Descriptive only ([benchmark](../../results/tables/unified_benchmark_v1.csv)). It is not a causal effect of language. |
| C3 | Training on synthetic questions helps find the Act but harms the exact section. | Supported on the legacy set ([comparisons](../../results/tables/unified_benchmark_v1_compare.csv)): Act Hit@10 +0.115, Hit@1 −0.050, one training seed. |
| C4 | v6 improves on its matched zero-shot control. | **Not established.** +0.014 on 72 questions. See C20. |
| C5 | Everyday wording causes retrieval failures. | **Not supported.** Formal rewriting showed no clear gain. |
| C6 | A score threshold makes Dhara safe to use. | **Not supported.** The score separates answerable from unanswerable questions weakly (AUROC 0.55 to 0.57). |
| C7 | Finding the Act first improves the system. | No evidence. Not planned. |
| C8 | The same encoder finds English-only law far more often from exam questions than from citizens' questions, also after matching. | Descriptive ([gap run](../../results/runs/gap_decomposition_v1.json)): 66.7% against 22.7%. Different question sets, so no cause is shown. |
| C9 | A citizen's story helps retrieval. | Exploratory ([shape pilot](../../results/runs/question_shape_pilot_v1.json)): question sentences alone lose 12.2 points. |
| C10 | Naming the legal issue helps about as much as naming the Act. | **Upper bound only** ([cue ladder](../../results/runs/oracle_cue_ladder_v1.json)). It uses the gold heading. Never report it as a system. |
| C11 | Our citizen labels are accurate. | **Not established.** 36 of the 55 legacy questions with a printed citation share a section with it. Say this in the paper. |

## Writing rules

- Write **Hit@k** for "at least one relevant section in the top k". Keep **Recall@k** for the share of relevant sections found. The BSARD and STARD papers use Recall@k in this second sense.
- Give the run, the number of questions, the comparison and the interval for every number in the abstract.
- Call a result confirmatory only if it comes from the locked run.
- Say in the metrics paragraph that sections with equal scores share a rank. Counted strictly, no adapter number changes, and BSARD baselines fall by at most 0.005 ([audit](../../results/runs/method_audit_sifat_v1.json)).
- Do not write "beats the state of the art". Name the metric, the benchmark and the papers.
- Do not describe the 480 questions as a random sample of citizens' problems.
- Do not write that the tool improves access to justice. We did not measure that.
- Keep chunk counts and provision counts apart: 39,484 chunks, 35,938 provisions, 1,227 Acts.

## Checks before the abstract is final

1. Has a teammate rerun every number in it? Sifat did for section 2 of the plan on 26 December, except the numbers from script 114.
2. Does GPU job 1 agree with C16? If not, C16 is limited to the adapter.
3. Did the reserved articles confirm C17? Report the answer either way.
4. Has the novelty search been repeated?
5. Can a reader see how much of each gain a simple control already reaches?
