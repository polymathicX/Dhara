# Sorup: data and review

[Team handoff](../HANDOFF.md) · [Research plan](../BLP_2027_TEAM_PLAN.md) · [How the citations were found](../../../scripts/99_build_advocate_citation_set.py)

**Next gate:** 4 January. The 294 reserved citations are checked.

The rewriting study is no longer required. Please do not draft question variants.

## Work queue

- [ ] **Check the reserved citations (294 rows, an hour or two).** Sarwad sends you `advocate_citation_review_v1.csv` privately. Put it in `data/interim/`. Each row shows a short piece of a published article, and the Act and section our script matched to it.
  - Write `y` in `same_citation_y_n` if the printed Act and section are the ones in `matched_act` and `matched_section`. Write `n` if not, and say why in `note`.
  - Do not judge whether the law is right, or useful, or still in force. Only answer: is this the same citation?
  - Rows with `reserved` in the first column come first. Answer all of them, because the scoring script refuses a missing answer.
  - Save as CSV in UTF-8, and check that the Bangla text still displays.
- [ ] **Check the legacy citations (124 rows).** Same question, for the rows marked `legacy`. The `development` rows are optional.
- [ ] **Give Sifat 60 rows** chosen by Sifat, without your answers, so that we can report agreement between two people.
- [ ] **Read 50 generated questions** from GPU job 5, when Sarwad sends them. For each: is it natural Bangla, and does the section answer it?
- [ ] **Optional: 40 to 60 new reader questions** published after 22 August 2026 whose reply prints a section. Only if the tasks above are done by 11 January. Keep the original text private and record the URL.
- [ ] **Write the data section** (corpus, 480 questions, advocate articles, the three public benchmarks, licences, privacy) by 1 February. Start from [question sources](../question-sources.md).

## Session log

Add a dated entry with the task, file names, counts and the next task. Do not paste newspaper text here.
