# Sifat: evaluation, statistics and reproduction

[Team handoff](../HANDOFF.md) · [Research plan](../BLP_2027_TEAM_PLAN.md) · [Result table](../../../results/tables/demand_study_v1.csv)

**Next gate:** 4 January. The main results are rerun, and the primary comparison and the removal experiment are recomputed.

## Setup

Run `python -m pytest -q` first. The scripts below also need files that are not in Git:

- The uncompressed corpus. [CLAUDE.md](../../../CLAUDE.md) has the command.
- The public benchmarks: `python scripts/98_question_blind_control.py --fetch --run-id <new_id>`, then `python scripts/103_answered_before.py --fetch`.
- Seven folders under `models/` that Sarwad sends you, about 0.9 GB: `index_bge_m3_acttitle_v1`, `index_bge_m3_zeroshot_v1`, `index_bge_m3_zeroshot_v6tpl`, `index_bge_m3_attempt4_v1`, `index_bge_m3_finetuned_v6`, `benchmarks_me5_small` and `ilsic_bge_small_en`. The first one holds vectors of private text, so do not share it further. The four other indexes are only needed for script 100.

## Work queue

- [x] **Rerun.** Run scripts [98](../../../scripts/98_question_blind_control.py), [100](../../../scripts/100_answered_question_adapter.py), [101](../../../scripts/101_wording_or_demand.py), [103](../../../scripts/103_answered_before.py), [107](../../../scripts/107_published_benchmarks.py), [108](../../../scripts/108_same_section_removed.py) and [109](../../../scripts/109_close_questions_removed.py), each with a new `--run-id` such as `answered_question_adapter_sifat_v1`. Compare with the frozen runs. Done when every number in section 2 of the plan matches to 0.001, or the difference is explained. The number of CPU threads can move a number by less than that, because nearly equal scores are then ordered differently. We checked this for script 107: one of its BSARD numbers went from 0.5706 to 0.5703 with another thread, and the others stayed the same.
- [x] **Recompute with your own code**, without importing our modules:
  - From `per_query` in [`demand_rehearsal_v2.json`](../../../results/runs/demand_rehearsal_v2.json): the primary difference (adapter minus frozen), its interval and its p-value.
  - The removal experiment on BSARD, from the vectors and the labels. Leave out the training questions about the same section and fit again for every test question. Script 108 uses a shortcut for this, so a plain refit is a real test of it.
- [x] **Audit the method.** Try to break these points and write down what you find:
  - Do folds ever separate two questions from the same article? (`group_folds` in [`provision_eval.py`](../../../src/dhara/provision_eval.py))
  - Are ridge, width and vote chosen only from training folds?
  - Do the published numbers in script 107 match the papers, and do our metrics follow their definitions?
  - In the two-by-two experiment, do the four training sets have the same number of pairs?
  - Is a near copy of a test question ever left in training after script 109 says it is gone? Read the closest pairs that remain on BSARD, where near copies are common.
  - Is the interval in `cluster_interval` right when a group has many questions, and when training sets were drawn several times?
- [ ] **Agreement.** Pick 60 rows of the review sheet at random, 30 reserved and 30 legacy. Answer them without seeing Sorup's answers, then report agreement and every disagreement. The rows are drawn (see the log); the answers have to come from a person.
- [ ] **After the lock:** rerun the confirmatory analysis from its `per_query` list.
- [ ] **Write the results section and the statistics paragraph** by 1 February.

## Session log

Add a dated entry with commands, results, problems and the next task. Never change a frozen run.

### 26 December 2026: reruns, independent recomputation and method audit

**Result: the numbers hold.** The three ticked tasks are done, and five points below need Sarwad before the method lock. Everything is exploratory. The reserved articles were not scored.

**Rerun.** Another machine (i3-1215U, 8 threads, Windows), public files checked by SHA-256, all seven vector folders from Sarwad. Scripts 98, 100, 101, 103, 107, 108 and 109 under `<study>_sifat_v1`, and script 102 with `--part development`. Scripts 108 and 109 took their settings from my own run of 103.

- All 164 numbers of ours in section 2 of the plan match to 0.001 ([comparison](../../../results/runs/rerun_comparison_sifat_v1.json)).
- Three of about 14,000 result numbers differ by more than 0.001 (at most 0.0018). None of them is in the plan. Each comes from a single question that moved over place 10. I checked the STARD one: its places 10 and 11 differ by 0.00000002.

**Recomputed without project modules** ([run](../../../results/runs/independent_recompute_sifat_v1.json)).

- Primary comparison on the development articles: +0.142 [0.068, 0.216], as in the frozen run. The exact sign-flip p-value is 0.00028 (0.00035 with 20,000 random draws). 22 articles gain, 5 lose, 68 stay equal. All 380 article scores also come out the same from the vectors and labels.
- BSARD removal: a new fit for each of the 204 test questions gives the same Hit@10 and nDCG@10 as script 108 for every question, with both settings. The shortcut is right. My own random draws give +0.521 where script 108 has +0.525.

**Audit** ([run](../../../results/runs/method_audit_sifat_v1.json)).

| Question | Answer |
|---|---|
| Do folds separate questions from one article? | No case is split. But two reader questions were printed in two articles, so they have two case names and sit in different folds: `prot_0035_01` with `prot_0037_08`, and `prot_0121_03` with `prot_0135_03`. Removing near copies does not change the gain on Dhara (+0.435). |
| Are settings chosen only from training folds? | Yes. I replaced the test part by noise and chose again: 0 of 19 choices moved (scripts 100, 101 on Dhara, 103 and 107). For ILSIC in script 101 I only read the code. |
| Do the published numbers match the papers? | Yes, all rows of script 107, read from the PDFs of the four papers. Average precision cut at 100, as in the first BSARD paper, gives 0.637 instead of 0.638. |
| Do the four training sets have equally many pairs? | Yes on ILSIC. On Dhara the average is equal (62), but the "once" sets have 57 to 68 per draw. The number of different questions is not equal on ILSIC, see point 1. |
| Are near copies left after script 109? | On BSARD, yes after `closest_5`: the full text of two training questions is still inside a test question. After `overlap_0.2` I found no copies among the closest pairs. |
| Is `cluster_interval` right? | Yes. It covers the truth in 93% to 95.5% of 1,000 simulations per design, with the real case sizes and 3 to 10 training draws. Ignoring the cases would give 69% to 81%. |

**For Sarwad, before the lock**

1. **Sections against wording needs a careful sentence at 2,000 pairs.** The cell with court-case sections and citizen wording has only about 1,004 different questions among its 2,000 pairs, others have up to 2,000. I repeated the experiment with no question used twice. Sections still matter more with tuned settings: +0.122 [0.093, 0.152] at 400 pairs and +0.044 [0.017, 0.071] at 900. With the default settings the difference at 900 is +0.018 [−0.012, 0.048]. The frozen run shows the same: all 24 settings favour sections on Dhara and on ILSIC with 400 pairs, but only 20 of 24 with 2,000 pairs. Of the other four, one has an interval below zero. I suggest: "sections matter more when there are few questions; with 2,000 the order depends on the learner".
2. **Equal scores share a place in our metrics.** Two relevant sections with the same score both get rank 1, so nDCG and average precision can exceed 1 (1.0096 for one BSARD question). The effect is small and never favours the adapter, whose numbers do not change. With every place given out once, the vote of the nearest questions loses at most 0.002 on BSARD, and the frozen encoder loses one hit there (0.356 to 0.351). Hit@10 does not change on the other three collections. This is probably also why 0.5706 became 0.5703 in script 107: one such question moved in my rerun too. I did not change `provision_eval.py`. Please decide whether to fix it or to state it.
3. **BSARD needs the stricter number.** Quote `overlap_0.2` (+0.293) and not only `closest_5` (+0.333). Removing every training question that shares 30% of the shorter text leaves +0.248 [0.171, 0.320].
4. **Put the two reprinted questions into one case**, or mention them.
5. **The first version of the adapter is level with the final one on the development articles** (0.516 against 0.500, difference −0.016 [−0.068, 0.037]). The plan does not say so. A reviewer will see it in the secondary contrasts.

**Agreement.** `python scripts/113_citation_agreement.py --draw` picked 30 reserved and 30 legacy rows ([keys](../../../data/annotation/citation_agreement_rows_v1.csv)). My sheet with empty answers is in `data/interim/` and stays private. Sorup should answer the full sheet as planned and not discuss these rows with me.

**Commands**

```bash
python scripts/110_compare_reruns.py --suffix sifat_v1 --run-id <new_id>
python scripts/111_independent_recompute.py --run-id <new_id>     # 7 minutes
python scripts/112_audit_demand_method.py --run-id <new_id>       # 29 minutes
python scripts/113_citation_agreement.py --score --run-id <new_id>   # when both sheets are filled in
```

**Blockers.** My answer on plan version 3 (section 7, training on the 480 questions) is due on 28 December. Agreement needs my 60 answers and Sorup's.

**Next task:** answer the 60 rows in `data/interim/advocate_citation_agreement_second_reader_v1.csv`. After that, draft the results section and the statistics paragraph from the matched numbers.
