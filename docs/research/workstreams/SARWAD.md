# Sarwad: research lead and method

[Team handoff](../HANDOFF.md) · [Research plan](../BLP_2027_TEAM_PLAN.md) · [GPU jobs](../GPU_JOBS.md) · [Novelty matrix](../BLP_2027_NOVELTY_MATRIX.md)

**Next gates:** team decision on plan version 3 by 28 December, then development checks and GPU jobs 1 and 1b by 4 January if hardware is available.

## Work queue

- [x] **Send Sifat the vectors** for the reruns, about 0.9 GB. [Sifat's setup section](SIFAT.md#setup) lists the seven folders. One of them holds vectors of private text, so use private storage.
- [ ] **Send Sorup the private review sheet**, `data/interim/advocate_citation_review_v1.csv`, through the team's private storage. It holds short pieces of newspaper text, so do not commit it or paste it into an issue.
- [ ] **GPU jobs 1 and 1b: fine-tuning.** After team agreement, repeat the section-by-wording experiment and compare matched disjoint and overlapping training arms with the same fine-tuned query encoder ([script 104](../../../scripts/104_finetune_query_encoder.py), [guide](../GPU_JOBS.md)). The [design audit](../../../results/runs/finetune_section_design_v1.json) and synthetic smoke test are complete. Done when seed 0 runs are finished and both comparisons are tabulated. Seeds 1 and 2 follow at the end of the job list. Scope conclusions to the methods supported by the results.
- [ ] **GPU jobs 2 to 6.** In the order of the guide. Drop the later ones if time runs out by 11 January.
- [ ] **Method lock, by 18 January.** Sifat has to agree with the five [audit decisions](../../../DECISIONS.md) of 27 December first. Check that settings in [`blp_demand_study_v1.json`](../../../configs/blp_demand_study_v1.json) are the ones everyone agreed on, set `method_locked` to `true` in a reviewed commit, then run script 102 on the reserved part once.
- [ ] **Novelty check** on 4 January and again before 7 February. The matrix lists what is still unchecked.
- [ ] **Writing:** expand the [working introduction, related work and removal section](../BLP_2027_MANUSCRIPT_DRAFT.md) into the full initial draft by 11 January. Fill pending results only from validated runs.

## Session log

### 27 December 2026: decisions on the method audit

- **Sifat's audit is settled, pending their review.** `DECISIONS.md` has one decision for each of the five points. The claim on sections and wording is now limited to small training sets, and BSARD is quoted with the stricter near-copy filter.
- **New result.** `python scripts/114_audit_followup.py --run-id audit_followup_v1` (5 minutes). On ILSIC citizen wording is worth more on the sections citizens ask about, at all 24 settings and in all four designs. On Dhara this is not shown. The run repeats 40 wording effects of the frozen runs, and all of them match. Tied scores change nothing on the development articles.
- **Draft.** The [manuscript](../BLP_2027_MANUSCRIPT_DRAFT.md) now has the method, the experiment on sections and wording, and the limitations.
- **No fine-tuning on the laptop.** BGE-M3 needs more memory than it has free. Jobs 1 and 1b still need the university GPU and the team's answer on section 7.
- **Next task:** the team's answer by 28 December, then GPU jobs 1 and 1b.

### 26 December 2026: method preparation and manuscript

- Updated the plan to distinguish learning ordinary-language interpretation from exposure to repeatedly requested provisions. The novelty recheck found explicit prior work on unseen provisions and target coverage. The contribution is the matched training-set manipulation and wording control.
- Added an equal-budget fine-tuning comparison with CPU design validation. `python scripts/104_finetune_query_encoder.py --design-only --run-id finetune_section_design_v1` produced the [five-fold audit](../../../results/runs/finetune_section_design_v1.json). `python scripts/104_finetune_query_encoder.py --smoke` completed two offline CPU steps on synthetic data. `python -m pytest -q -p no:cacheprovider` passed 92 tests. GPU results are pending.
- Prepared the first [manuscript sections](../BLP_2027_MANUSCRIPT_DRAFT.md). The 480-question exception still needs team agreement. The reserved evaluation remains locked pending citation review and method lock.
- Prepared the private transfer files in `data/interim/blp_handoff_20261226/`. The Sifat ZIP contains the required index files and only development article vectors in the two article views. The printed-citation CSV is ready for Sorup. Both files await transfer through the team's private storage.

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
