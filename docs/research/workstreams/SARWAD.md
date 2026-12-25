# Sarwad: research lead and method

[Team handoff](../HANDOFF.md) · [Research plan](../BLP_2027_TEAM_PLAN.md) · [GPU jobs](../GPU_JOBS.md) · [Novelty matrix](../BLP_2027_NOVELTY_MATRIX.md)

**Next gate:** 4 January. GPU job 1 done, and both teammates agree with plan version 3.

## Work queue

- [ ] **Send Sifat the vectors** for the reruns, about 0.9 GB. [Sifat's setup section](SIFAT.md#setup) lists the seven folders. One of them holds vectors of private text, so use private storage.
- [ ] **Send Sorup the private review sheet**, `data/interim/advocate_citation_review_v1.csv`, through the team's private storage. It holds short pieces of newspaper text, so do not commit it or paste it into an issue.
- [ ] **GPU job 1: fine-tuning.** Repeat the experiment on sections and wording with a fine-tuned question encoder ([script 104](../../../scripts/104_finetune_query_encoder.py), [guide](../GPU_JOBS.md)). Done when seed 0 is finished and its table is in the plan. Seeds 1 and 2 follow at the end of the job list. If it contradicts the adapter result, limit claim C16 to the adapter.
- [ ] **GPU jobs 2 to 6.** In the order of the guide. Drop the later ones if time runs out by 11 January.
- [ ] **Method lock, by 18 January.** Check that settings in [`blp_demand_study_v1.json`](../../../configs/blp_demand_study_v1.json) are the ones everyone agreed on, set `method_locked` to `true` in a reviewed commit, then run script 102 on the reserved part once.
- [ ] **Novelty check** on 4 January and again before 7 February. The matrix lists what is still unchecked.
- [ ] **Writing:** introduction, related work and method. First full draft by 11 January.

## Session log

### 25 December 2026, morning: answered questions

- **Main result.** In four collections 72% to 99% of the test questions need a section that already answered a training question ([run](../../../results/runs/answered_before_v1.json)). Without those training questions the adapter's gain is gone. Without equally many similar questions about other sections the gain stays ([run](../../../results/runs/same_section_removed_v1.json)). Repeated questions do not explain it, except partly on BSARD ([run](../../../results/runs/close_questions_removed_v1.json)).
- **The model.** The adapter in [`adapter.py`](../../../src/dhara/adapter.py) moves the frozen retriever from 0.354 to 0.792 Hit@10 in cross-validation ([run](../../../results/runs/answered_question_adapter_v2.json)). On BSARD and STARD it ranks the right section higher than published trained retrievers, but not at depth ([run](../../../results/runs/published_benchmarks_v1.json)). The demo can use it with `DHARA_ANSWERED=1`. It is off by default, because it was fitted on questions the demo shows as examples.
- **Sections or wording.** Sections matter more, and wording also counts ([run](../../../results/runs/wording_or_demand_v3.json)). A first version said that wording hardly matters. That was wrong: the learner was too weak, and some synthetic questions had wrong labels. `DECISIONS.md` explains it.
- **Labels without a lawyer.** [Script 99](../../../scripts/99_build_advocate_citation_set.py) reads sections that advocates printed in their own articles. 100 articles are reserved and unscored. The [rehearsal](../../../results/runs/demand_rehearsal_v2.json) on 95 development articles gives +0.142 [0.068, 0.216].
- **Reproduce:** `python scripts/100_answered_question_adapter.py --run-id <new>`, and scripts 98, 101, 103, 107, 108 and 109 in the same way. Each takes one to six minutes on a CPU once the vectors exist.
- **Next task:** the first unticked item above.

### 25 December 2026, night: pilots for plan version 2

- **Pilots, all exploratory.** `python scripts/94_question_shape_pilot.py` (about 6 minutes on CPU), `python scripts/95_gap_decomposition.py` (seconds), `python scripts/96_oracle_cue_ladder.py` (about 2 minutes).
- **Cue study runner.** `scripts/97_run_cue_study.py` works on the toy file. It refuses unreviewed rows, identifier leaks and the reserved partition. It is no longer needed for the paper.
