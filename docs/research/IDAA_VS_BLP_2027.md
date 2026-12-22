# Dhara: IDAA 2027 versus BLP 2027

Assessed 14 December 2026, Asia/Dhaka. This extends the [BLP roadmap](BLP_2027_SUBMISSION_ROADMAP.md); it does not assume that its proposed annotation or experiments have since been completed. No submission or organizer contact was made.

## Recommendation

**BLP is the better research match for Dhara. IDAA Track 3 is a valid, more locally convenient alternative if attendance or a domestic conference is the overriding requirement.** On the current documented evidence, prioritize BLP rather than rushing the same paper into IDAA.

This judgment concerns contribution, audience and preparation time. It is not an estimate of acceptance probability or a claim that all workshops are better than general conferences. No reliable comparable acceptance-rate or review-quality evidence was established.

## Verified venue facts

IDAA is the second International Conference on Intelligent Data Analysis and Applications. Its Track 3 covers computer vision and NLP, explicitly including multilingual work in resource-constrained settings. The homepage announces 11–12 June 2027 at DIU, Dhaka, and labels IEEE record 72997 as approval pending. [IDAA homepage](https://idaa.diu.edu.bd/).

IDAA requires an anonymized English IEEE-format paper, normally 4–6 pages, through PROCONF. Its author instructions require originality and no concurrent consideration elsewhere. Presentation is mandatory; the instructions mention an oral or virtual option. [IDAA author instructions](https://idaa.diu.edu.bd/author/submission).

BLP's CFP expressly includes datasets, benchmarks, evaluations and applications focused on Bangla. It allows 8-page full papers and 4-page short papers with double-blind review. Its submission date is 15 February 2027, 23:59 AoE; the submission portal and any ARR route remain TBA in the page reviewed. [BLP CFP](https://blp-workshop.github.io/cfp).

| Planning date | IDAA | BLP |
|---|---|---|
| Submission | 31 December 2026 | 15 February 2027, 23:59 AoE |
| Time remaining from 14 December | 17 calendar days | 63 calendar days to the published date |
| Decision | 31 March 2027 | 26 March 2027 |
| Camera-ready | 10 May 2027 | 16 April 2027 |

IDAA dates were verified by directly fetching the site's [public schedule API](https://idaa.diu.edu.bd/admin/api/conference-dates); BLP dates are from its [CFP](https://blp-workshop.github.io/cfp). The intervals are calendar calculations. IDAA's precise submission cutoff timezone was not established; do not import BLP's AoE rule. See the companion [IDAA requirements notes](idaa-2027-official-requirements.md) for verification details.

## Fit with Dhara's actual contribution

| Criterion | BLP | IDAA Track 3 | Assessment |
|---|---|---|---|
| Bangla citizen questions and formal legal evidence | Central to the language community | Fits a general NLP application track | BLP provides the closer audience |
| Bangla-query retrieval against English and Bangla statutes | Direct cross-lingual and low-resource research question | Explicitly within scope | Both fit; BLP is more specialized |
| Reusable questions, qrels and a provision corpus | An expressly invited resource/benchmark contribution | Needs a convincing NLP/application evaluation | BLP is easier to frame around the resource itself |
| Act identification improves while exact provision ranking regresses | A focused retrieval diagnostic with linguistic implications | A useful application/representation trade-off | Both possible; explain what generalizes beyond the demo |
| An implemented public-service search system | Useful context and application evidence | Strong applied framing | IDAA is reasonable if the system evaluation is the main contribution |
| Available writing space | Eight-page full-paper option | Normally four to six IEEE pages | BLP offers room for provenance, annotation, controls and errors; layouts are not directly comparable |
| Attendance burden for a Bangladesh-based team | Overseas workshop; current participation arrangements need verification | Domestic venue, with virtual presentation mentioned | IDAA is likely simpler logistically; exact fees and conditions are unresolved |
| Publication pathway | Earlier BLP proceedings are available in ACL Anthology | Current organizer claim is conditional IEEE Xplore consideration | Verify this edition's final arrangements; neither a logo nor a venue label guarantees indexing |

The audience and manuscript-framing conclusions are recommendations inferred from each call, not organizer statements about how Dhara would be reviewed. Previous BLP publication history is visible in the [BLP 2025 proceedings](https://aclanthology.org/volumes/2025.banglalp-1/). That is evidence of history, not a guarantee about an unaccepted 2027 manuscript. BLP is a workshop co-located with NAACL, not the NAACL main research track.

Track 3 does not require Dhara to include vision, speech, generation, or a new model architecture. Its NLP component is sufficient. Equally, a health-related conference theme does not require changing Dhara into a healthcare project when the track explicitly covers NLP. Adding unrelated features would weaken the research focus and consume the remaining time.

## Project readiness matters more than eligibility

The prior audit is still the evidence base for this comparison. I re-read the planning documents and checked the pertinent existing comparison rows, rather than rerunning training or rescanning the entire codebase.

The current corpus is substantial: 39,484 chunks representing 35,938 provisions across 1,227 Acts. The labelled collection has 480 answerable and 72 unanswerable rows. Those are useful foundations for either venue. [Corpus statistics](../../results/tables/corpus_stats.csv), [gold audit](../../results/runs/gold_audits_v1.json).

However, the matched-control v6 comparison adds one Hit@10 success on the 72-question dev+test population; its paired interval includes zero. The stronger existing diagnostic is synthetic-only attempt4: Act Hit@10 improves by 11.46 percentage points, while provision Hit@1 decreases by 5.00 points and nDCG@10 also declines. These are existing query-bootstrap results, not new replications. [Script-generated comparisons](../../results/tables/unified_benchmark_v1_compare.csv).

For either venue, the paper should ask why adaptation can improve identifying a statute without improving its precise supporting provision. It should not advertise a proven broad retrieval improvement. A dataset contribution also needs an honest annotation account: the audit records 512 single-annotator rows and 18 LLM-adjudicated rows. [Gold provenance audit](../../results/runs/gold_audits_v1.json).

The immediate work is therefore independent label checking, expert involvement, correct metric terminology, reproducible matched baselines, and carefully bounded claims. IDAA's broader scope does not remove these requirements. The additional 46 calendar days before BLP's deadline matter because human validation and confirmation cannot reliably be compressed into a formatting sprint.

This assessment has not verified completion of the earlier roadmap's fresh confirmation set or expert review. If those activities happened since the earlier audit, reassess readiness with their actual records before deciding. Do not assume the project stood still simply because this research has not verified newer work.

## Two possible manuscripts, without changing the project

**For BLP:** lead with the Bangla citizen-to-provision task, language/provision granularity, annotation provenance, benchmark construction and retrieval diagnostics. Suggested title: *Dhara: Benchmarking Citizen-to-Provision Retrieval over Bangla and English Bangladeshi Statutes.* Prioritize multilingual controls, multi-relevance metrics and language-specific error analysis.

**For IDAA:** lead with a reproducible statutory information-retrieval system and a measured adaptation trade-off. Suggested title: *Dhara: Evaluating Cross-Lingual Statutory Retrieval for Bangla Citizen Queries.* Use a compact system description, same-population retrieval results, an Act/provision analysis, implementation/resource costs if measured, and explicit limitations. Do not claim proven access-to-justice impact without user evidence or demonstrate “efficiency” only by counting LoRA parameters.

These are alternative framings of the same core work. Changing title, template, or introduction does not create two independent contributions suitable for simultaneous publication.

## Publication and administration checks

The homepage's pending IEEE status means Xplore inclusion must be treated as conditional. The author page also states that quality-compliant presented papers will be submitted for inclusion, not that every accepted paper is guaranteed publication or database indexing. The current conference record was not independently verified in IEEE's directory during this assessment. Confirm its status with the publication chair before relying on IEEE/Scopus requirements for a degree or funding decision.

The live schedule API advertises June, while the [TPC-chair message](https://idaa.diu.edu.bd/messages/tpc-chair) and [organizing-chair message](https://idaa.diu.edu.bd/messages/organizing-chair) mention 20–21 November 2027. This is a website consistency problem requiring clarification, not evidence by itself that the conference is illegitimate. The public [PROCONF event listing](https://www.myproconf.com/events/) agrees with the June dates.

A verified fee schedule was not found. Confirm the author/student rate, registration per paper versus per person, virtual availability, extra-page charges, refund/no-show terms, the exact submission deadline time, and the final event dates. Do not assume that a local conference is free or that provisional publication claims satisfy institutional indexing rules. Organizer verification questions can be sent to the publication contact listed on the site; no message was sent as part of this work.

The old BLP report is dated 18 November. This comparison rechecks the regular CFP only; it does not refresh every BLP shared-task schedule or platform instruction. If pursuing a separate shared-task paper, verify that task's current dates and rules independently.

## The calendar prevents a straightforward fallback

IDAA closes first, but its 31 March decision arrives after BLP's 15 February submission date. BLP's decision also arrives after IDAA's current submission deadline. Therefore **neither is a simple rejection-then-resubmit fallback for the other under the published calendar**.

IDAA explicitly requires the paper not to be under consideration elsewhere. Do not submit the same or substantially overlapping manuscript to both during overlapping review periods. The possibility of an ARR route does not grant an exception: [ARR's CFP](https://aclrollingreview.org/cfp#multiple-submission-policy) prohibits concurrent external review while ARR review is active. BLP's direct-submission implementation is still unannounced, so do not present ARR rules as a confirmed BLP-specific procedure.

If submitting to IDAA first and later switching to BLP, obtain confirmation of withdrawal before submitting the same work to BLP; that gives up the IDAA submission rather than preserving both options. Two papers would need genuinely distinct research questions, evidence and contributions, transparent treatment of overlap, and compliance with both venues' rules. Two minor variations of Dhara are not a good use of the available effort.

## Decision and next steps

Choose **BLP** if the goal is a strong Bangla/legal-NLP research contribution, relevant specialist feedback, and time to repair evaluation. Choose **IDAA** if a domestic presentation or a general applied-conference route is a firm requirement, a credible manuscript can be completed by 31 December, and its pending publication arrangements are acceptable after confirmation.

For the documented project state, the recommended choice remains **BLP as the primary destination for the core Dhara paper**. Treat IDAA as an alternative decision now, not an automatic backup later. A broader conference title is not a reason to deprioritize a specialist workshop that matches the research more closely.

By 18 December, decide the primary venue with the supervisor and confirm any institutional indexing or travel constraints. If choosing IDAA, reserve the remaining time for label/provenance audit, controlled tables and a concise six-page manuscript; do not begin a large new architecture. If choosing BLP, refresh the November roadmap against actual December progress and protect January for validation and final evaluation. In either case, choose evidence quality before adding another task or feature.

Not checked: authenticated PROCONF, final fees, independent IEEE approval, or new experimental runs. Principal risks: pending publication arrangements, conflicting IDAA event dates, and unresolved Dhara annotation/evaluation weaknesses.
