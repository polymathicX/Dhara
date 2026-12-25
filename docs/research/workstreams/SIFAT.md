# Sifat: evaluation, statistics and reproduction

[Team handoff](../HANDOFF.md) · [Research plan](../BLP_2027_TEAM_PLAN.md) · [Result table](../../../results/tables/demand_study_v1.csv)

**Next gate:** 4 January. The main results are rerun, and the primary comparison and the removal experiment are recomputed.

## Setup

Run `python -m pytest -q` first. The scripts below also need files that are not in Git:

- The uncompressed corpus. [CLAUDE.md](../../../CLAUDE.md) has the command.
- The public benchmarks: `python scripts/98_question_blind_control.py --fetch --run-id <new_id>`, then `python scripts/103_answered_before.py --fetch`.
- Seven folders under `models/` that Sarwad sends you, about 0.9 GB: `index_bge_m3_acttitle_v1`, `index_bge_m3_zeroshot_v1`, `index_bge_m3_zeroshot_v6tpl`, `index_bge_m3_attempt4_v1`, `index_bge_m3_finetuned_v6`, `benchmarks_me5_small` and `ilsic_bge_small_en`. The first one holds vectors of private text, so do not share it further. The four other indexes are only needed for script 100.

## Work queue

- [ ] **Rerun.** Run scripts [98](../../../scripts/98_question_blind_control.py), [100](../../../scripts/100_answered_question_adapter.py), [101](../../../scripts/101_wording_or_demand.py), [103](../../../scripts/103_answered_before.py), [107](../../../scripts/107_published_benchmarks.py), [108](../../../scripts/108_same_section_removed.py) and [109](../../../scripts/109_close_questions_removed.py), each with a new `--run-id` such as `answered_question_adapter_sifat_v1`. Compare with the frozen runs. Done when every number in section 2 of the plan matches to 0.001, or the difference is explained. The number of CPU threads can move a number by less than that, because nearly equal scores are then ordered differently. We checked this for script 107: one of its BSARD numbers went from 0.5706 to 0.5703 with another thread, and the others stayed the same.
- [ ] **Recompute with your own code**, without importing our modules:
  - From `per_query` in [`demand_rehearsal_v2.json`](../../../results/runs/demand_rehearsal_v2.json): the primary difference (adapter minus frozen), its interval and its p-value.
  - The removal experiment on BSARD, from the vectors and the labels. Leave out the training questions about the same section and fit again for every test question. Script 108 uses a shortcut for this, so a plain refit is a real test of it.
- [ ] **Audit the method.** Try to break these points and write down what you find:
  - Do folds ever separate two questions from the same article? (`group_folds` in [`provision_eval.py`](../../../src/dhara/provision_eval.py))
  - Are ridge, width and vote chosen only from training folds?
  - Do the published numbers in script 107 match the papers, and do our metrics follow their definitions?
  - In the two-by-two experiment, do the four training sets have the same number of pairs?
  - Is a near copy of a test question ever left in training after script 109 says it is gone? Read the closest pairs that remain on BSARD, where near copies are common.
  - Is the interval in `cluster_interval` right when a group has many questions, and when training sets were drawn several times?
- [ ] **Agreement.** Pick 60 rows of the review sheet at random, 30 reserved and 30 legacy. Answer them without seeing Sorup's answers, then report agreement and every disagreement.
- [ ] **After the lock:** rerun the confirmatory analysis from its `per_query` list.
- [ ] **Write the results section and the statistics paragraph** by 1 February.

## Session log

Add a dated entry with commands, results, problems and the next task. Never change a frozen run.
