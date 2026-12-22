# BLP 2027 team handoff

The workshop study asks which changes in everyday Bangla wording, legal terminology, organization and language affect retrieval of the same designated provision. Work from the [team plan](BLP_2027_TEAM_PLAN.md), which specifies the hypotheses, experiment IDs, milestones and evaluation safeguards. [Related work](BLP_2027_RELATED_WORK_AND_DESIGN.md) establishes the proposed contribution and closest prior research.

## Find your workstream

| Member | Owns | Start and resume here |
|---|---|---|
| Sarwad | Research lead, retrieval method and integration | [Sarwad's workstream](workstreams/SARWAD.md) |
| Sorup | Data, language variants, provenance, review and evaluation custody | [Sorup's workstream](workstreams/SORUP.md) |
| Sifat | Evaluation, metrics, statistics, and reproduction | [Sifat's workstream](workstreams/SIFAT.md) |

## Start a session

1. Check `git status --short --branch`, fetch `origin`, and read the latest version of the named workstream from the agreed integration branch. Normally this is `origin/master`. If master predates the research handoff, fetch `origin/research/blp-2027-cue-study` and use it as the starting point. Preserve any local work. Create a focused branch such as `blp/sorup/source-eligibility` or use an existing branch for that task.
2. Read the current milestone in the member's workstream and the linked sections of the team plan. Check the actual repository artifacts and recent Git history (`git log -10 --oneline`). Treat checked-off tasks as complete only when the cited artifacts and validation are present. The [research index](README.md) points to the existing scripts, data, results and reproduction instructions.
3. Carry out the first incomplete task. Use the listed acceptance criteria, check relevant dependencies, and deliver any independent work if a teammate's input is pending. Ask the member for a decision only when the choice changes the research protocol or requires unavailable human evidence. The January 4 feasibility gate and subsequent deadlines are in the team plan.
4. Run relevant checks. Put measured outputs in versioned `results/runs/` or `results/tables/`. Maintain the frozen inputs and results, and use development question groups for method selection. Keep private question text and the newly prepared final evaluation variants in approved private storage. AI proposals require human review, and legal applicability requires appropriate qualified review. Consult the plan for the exact claim scope.
5. Update only your workstream log with completed tasks, paths, commands, actual results, any blocked dependencies and the next concrete task. Record protocol changes in `DECISIONS.md` after discussion with the team. Commit with a scoped message such as `data(sorup): audit development control eligibility` or `eval(sifat): verify provision metrics` using the member's configured Git identity. Push the member's topic branch when authorized and open a focused PR for teammate review. Keep AI assistance disclosed according to the paper policy and human contributors credited accurately.

## Starter prompt

Copy this prompt and replace `[NAME]` with Sarwad, Sorup or Sifat.

```text
I am [NAME], working on Dhara for BLP 2027. Read AGENTS.md (or CLAUDE.md),
docs/research/HANDOFF.md, my named workstream, and the current team plan.
Fetch origin and inspect the latest master. If the research handoff has not
been merged into master yet, use origin/research/blp-2027-cue-study instead.
Preserve my existing work and create or resume my focused topic branch.
Find my first incomplete task from the workstream and verify its dependencies.
Execute the task and its validation, save reproducible outputs, and update my
workstream log with evidence, blockers and the next concrete action.
Keep the controlled Bangla query-cue research question, frozen evaluation,
data privacy and teammate boundaries intact. Commit the work with my Git
identity. Ask me only for material decisions or human review that you need.
```

For later sessions the same prompt resumes from the member's updated workstream. The team's intended integration point is master after reviewed changes are merged. A member should pull the current integration branch before beginning dependent work.
