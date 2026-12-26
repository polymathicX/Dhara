# BLP 2027 team handoff

The paper asks what a statute retriever learns from answered questions: how to map everyday language to law, or which sections recur in later questions. The adapter results show a strong contribution from earlier answers about the same sections. Work from the [team plan](BLP_2027_TEAM_PLAN.md).

> **Read first, updated 27 December: plan version 3 needs your answer by 28 December.** The paper has a new centre, and the paired rewriting study of version 2 (C0 to C3, CF, E0) is no longer required.
>
> - **Sorup:** stop drafting question variants. Your main task is now a list of 294 yes-or-no checks, with no relevance judgements. See [your workstream](workstreams/SORUP.md).
> - **Sifat:** the reruns and the audit are done, and the numbers hold. Next are the 60 agreement answers, a look at the five decisions in `DECISIONS.md` (27 December) and a rerun of script 114. See [your workstream](workstreams/SIFAT.md).
> - **Everyone:** version 3 uses the 480 legacy questions as training data, with cross-validation. That changes our rule that gold questions are never trained on. Read section 7 of the plan and say yes or no.

## Find your workstream

| Member | Owns | Start and resume here |
|---|---|---|
| Sarwad | Research lead, method, GPU jobs and integration | [Sarwad's workstream](workstreams/SARWAD.md) |
| Sorup | Data, citation check, provenance and review | [Sorup's workstream](workstreams/SORUP.md) |
| Sifat | Evaluation, statistics and reproduction | [Sifat's workstream](workstreams/SIFAT.md) |

## Start a session

1. Run `git status --short --branch`, fetch `origin`, and read the newest version of your workstream on `origin/master`. Keep any local work, and create a branch such as `blp/sorup/citation-check`.
2. Read the current gate in section 6 of the plan. Trust a ticked task only if its files are there.
3. Do the first unfinished task. If you wait for a teammate, do independent work meanwhile.
4. Save measured results as new files in `results/runs/` or `results/tables/`. Never change a frozen run. Newspaper text and the review sheet stay in private storage.
5. Add a dated entry to your own workstream log: what you did, commands, results, blockers, next task. Record changes to the protocol in `DECISIONS.md` after the team agrees. Commit with your own Git identity, push your branch and open a pull request for one teammate.

## Starter prompt

Copy this prompt and replace `[NAME]` with Sarwad, Sorup or Sifat.

```text
I am [NAME], working on Dhara for BLP 2027. Read AGENTS.md (or CLAUDE.md),
docs/research/HANDOFF.md, my named workstream, and the current team plan.
Fetch origin and inspect the latest master.
Keep my existing work and create or resume my own topic branch.
Find my first unfinished task and check what it depends on.
Do the task, validate it, save reproducible outputs, and update my
workstream log with evidence, blockers and the next concrete action.
Do not score the reserved advocate articles, do not change frozen runs, and
do not commit newspaper text. Commit with my Git identity. Ask me only for
material decisions or for human review that you need.
```

The same prompt works for later sessions.
