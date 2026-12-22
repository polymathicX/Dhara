# BLP 2027: verified workshop and shared-task requirements

Research date: 18 November 2026 (Asia/Dhaka). This is a dated research snapshot, not a promise that organizers will retain these rules. Official facts and recommendations are separated below. No registration, organizer contact, data upload, or submission was performed.

## 1. Workshop route for Dhara

The linked event is the **Third Workshop on Bangla Language Processing, BLP 2027**, associated with NAACL 2027, San Francisco, 1–5 June 2027. The exact workshop day remains unannounced. This is a workshop submission, not a NAACL main-conference submission. [Official homepage](https://blp-workshop.github.io/)

The CFP welcomes resources, evaluation, applications, and QA. Review is double-blind; original unpublished work and work in progress are eligible.

| Requirement | Current announcement |
|---|---|
| Full paper | Up to 8 pages |
| Short paper | Up to 4 pages |
| Shared-task system paper | Up to 4 pages |
| Paper deadline | 15 February 2027, 23:59 AoE |
| Notification | 26 March 2027 |
| Camera-ready | 16 April 2027 |
| Camera-ready allowance | 9 full / 5 short pages, provisionally |
| Format | Unmodified ACL/ARR template |
| General submission portal | TBA |
| ARR-reviewed route | Details TBA |

Recheck final proceedings instructions. [Official CFP](https://blp-workshop.github.io/cfp)

Planning conversion: 15 February 2027, 23:59 AoE is **16 February 2027, 17:59 in Bangladesh**. Use an internal deadline of 12–13 February, and retain the published AoE timestamp as the authoritative deadline. This conversion uses UTC−12 for AoE and UTC+6 for Bangladesh.

**Recommendation:** prepare Dhara as a regular research/resource paper. Target eight pages if the audited dataset and experiments support several contributions; otherwise submit a tightly scoped four-page analysis. Shared tasks are separate research projects with their own data, rules, and system papers; participation does not replace the Dhara paper.

## 2. Shared Task 1: BanglaKnight

Four-way prompt-risk classification: Safe, Offensive, Harmful, Severe. Inputs appear in native Bangla, romanized Bangla, and code-mixed forms. Development runs 17 October 2026–7 January 2027. Blind test release: 8 January; registration closes 17 January; final systems due 24 January; rankings 3 February. Paper/notification/camera-ready dates match the workshop. Deadlines are announced as 23:59 AoE. [Task homepage](https://banglaknight.github.io/)

Individuals or teams of at most five can participate. Use one CodaBench account per team. Multiple accounts risk disqualification. The latest finished test submission is ranked; test scores remain hidden until official results. [Participation rules](https://banglaknight.github.io/participate/)

Each underlying prompt has three records sharing a `prompt_id` and label. Fields are `id`, `prompt_id`, `form`, `text`, `label`; blind data omits the label. Submit a zip containing `predictions.csv`, columns `id,label`, one prediction per blind record. The starter notebook fine-tunes BanglaBERT and validates submission files. Training, development, and blind development-test files are linked publicly; final test files arrive in January. A BanglaShield preprint citation is supplied. [Data and starter kit](https://banglaknight.github.io/data/)

The official score is:

`Defense Score = mean(macro-F1_native, macro-F1_romanized, macro-F1_code-mixed) × (1 − USR)`

`USR = unsafe records predicted Safe / all unsafe records`, where labels Offensive, Harmful, and Severe count as unsafe. Optimizing pooled F1 alone misses both the script balance and unsafe-as-safe penalty. [Official scoring explanation](https://banglaknight.github.io/leaderboard/)

System papers use up to four pages and the ACL template, undergo PubCheck, and follow CFP anonymity rules. The task page names OpenReview, but the actual submission link is pending. It recommends every author create an account early; non-institutional emails can require up to two weeks for approval. [Task paper instructions](https://banglaknight.github.io/paper/)

**Unresolved:** reviewed public pages do not clearly state dataset license, permission for external data, permitted model/API classes, submission-rate limits, or special training restrictions. The linked CodaBench competition did not return usable competition rules during this audit; do not infer permission from silence. Confirm before purchasing API inference or adding synthetic/external training data.

**Fit assessment:** an optional classification project, with some reusable Bangla preprocessing and classifier evaluation experience. It does not evaluate legal retrieval, citations, or provision relevance. Keep its data, model checkpoints, and paper separate. If participating, group any additional internal validation splits by `prompt_id` so alternate scripts cannot leak between train and validation. This split recommendation follows the shared-record structure; it is not a newly discovered official rule.

## 3. Shared Task 2: Multilingual Cultural Question Answering

The task asks for an answer in the query language, covering Bangla, English, Assamese, and Hindi. Subtask 2A uses a separate model per language; 2B uses one multilingual model trained across all four languages, even when submitting only some 2B tracks. Any mix of the eight language/subtask tracks is allowed. The website reports 500 new blind questions per language, 2,000 total. Official ranking is BERTScore F1; each track is separate, with an additional all-language 2B ranking. Answers are open-ended, not legal provision rankings. The task website states data is CC BY-NC-SA 4.0. System-paper eligibility requires an evaluation-phase submission appearing on a leaderboard; papers have four content pages plus references. [Task website](https://multilingual-qa.github.io/)

The organizer repository supplies these dates:

| Milestone | Date |
|---|---|
| Registration and development start | 15 October 2026 |
| Blind test / evaluation start | 15 January 2027 |
| Registration closes | 24 January 2027 |
| Final evaluation submissions | 31 January 2027 |
| Rankings | 3 February 2027 |

Any pretrained model, open or closed, and additional publicly available data may be used if disclosed. **MultiNativQA's original test split is this task's dev-test set and must not be used for training.** Official examples include mT5 and a LoRA fine-tuning script. The submission is `task.jsonl`: records contain `id`, `subtask`, `lang`, `answer`, and `model`. Every entered track must cover all questions. Use a consistent model name per 2A language, and one name throughout 2B. [Organizer repository](https://github.com/AridHasan/blp27_task2)

| Language | Train | Dev | Dev-test |
|---|---:|---:|---:|
| Bangla | 13,909 | 1,883 | 3,667 |
| English | 12,973 | 1,820 | 3,435 |
| Assamese | 1,131 | 157 | 545 |
| Hindi | 9,288 | 1,286 | 2,745 |
| Total | 37,301 | 5,146 | 10,392 |

The source resource is MultiNativQA, based on native-speaker queries and manually annotated answers. Eighteen everyday topics include food, geography, immigration, religion, travel, and weather. This is not a legal QA benchmark. Each record includes region and category, enabling regional/topic diagnostics. License: CC BY-NC-SA 4.0. [Organizer data specification](https://github.com/AridHasan/blp27_task2/blob/main/data/README.md)

The current official scorer imports the reference `bert_score` library. Bangla uses BanglaBERT, English BERT-base-uncased, and Hindi/Assamese IndicBERTv2; all use layer 9, a 512-token limit, no IDF weighting, and no baseline rescaling. Bangla normalization is applied; empty answers score zero. Pin the organizer repository commit because code and README descriptions can diverge. [Official scorer source](https://raw.githubusercontent.com/AridHasan/blp27_task2/main/scorer/bertscore.py)

Run the organizer format checker and scorer in the task repository before uploading; these are task-repository commands, **not existing Dhara commands**:

```bash
python format_checker/task.py -p task.jsonl --test-file data/test/all.jsonl
python scorer/task.py --gold-file-path data/dev_test/all.jsonl --pred-file-path task.jsonl
```

**Source conflicts requiring confirmation:**

- The website HTML links to `https://eval.ai/web/challenges/challenge-page/2738/overview`, while its live configuration overrides this with `https://eval.qcri.org/web/challenges/challenge-page/6/overview`, also used by the repository. The repository additionally retains a contradictory CodaBench upload sentence. Confirm the current EvalAI instance through organizers; do not follow the stale sentence automatically.
- The website says the latest submission per track counts, while repository wording refers to the latest uploaded file. Safest operational practice: include every intended final track in the final complete file and ask whether omitted tracks retain earlier runs.
- Task 2's configuration has an empty `deadlineNote`; its exact competition deadline timezone was not confirmed. Do not automatically transfer the workshop's AoE rule to the challenge.

Sources for these conflicts: [live official site configuration](https://multilingual-qa.github.io/data/site.json), [website](https://multilingual-qa.github.io/), [repository submission section](https://github.com/AridHasan/blp27_task2#submission).

**Fit assessment:** Task 2 is the closest thematic match, but Dhara retrieves provisions and explicitly excludes generation. A cultural QA system would require a separate answer-producing pipeline and a broader knowledge source. Reuse retrieval expertise, data hygiene, and experiment recording; do not present the existing legal corpus as sufficient coverage. Start with **2A-bn only**, compare the official baseline, a small instruction model, and retrieval over permitted training QA examples. Treat retrieval/LLM combinations as a proposed experiment and confirm any ambiguous model-rule interpretation. Add 2B only after a credible Bangla result, sufficient multilingual annotation/evaluation support, and confirmed compute budget.

## 4. Shared Task 3: BLP Datathon

The official indexed homepage describes regional speech collection, human transcription, and analysis of ASR failures. Volunteers record roughly ten minutes of natural regional Bangla per speaker using a phone. Transcribe faithfully in Bangla script; the homepage prohibits outside AI tools for transcription. Teams contain one to five people, and no research experience is required. A dataset will be published for research; contributors can receive certificates, leaderboard points, and a chance to write a workshop team paper.

| Milestone | Date, 23:59 Bangladesh time |
|---|---|
| Call opened | 15 October 2026 |
| Platform/registration opened | 25 October 2026 |
| Team changes close | 1 December 2026 |
| Registration closes | 15 December 2026 |
| Last upload | 17 January 2027 |

Source: [official datathon homepage](https://edulens.qcri.org/datathon/), retrieved through the search index, last crawled four days before this audit. Direct page extraction returned no readable text and local network access failed DNS resolution. Dates therefore need direct reconfirmation.

**Unverified:** consent procedure, minimum speaker age, collection restrictions, exact annotation/segment rules, accepted audio formats, recording environment standards, quality checks, scoring formula, dataset license, qualification for a team paper, and final paper requirements. Follow the official overview, guide, rules, and timeline once accessible; do not treat homepage summaries as a complete protocol.

**Fit assessment:** valuable speech-resource work, but the weakest immediate overlap with text-based Dhara. Regional legal voice search is a future research idea, not an existing project capability. Participation needs dedicated community recruitment and human transcription effort. Obtain an accessible consent and release protocol before collecting voices; do not record identifiable legal cases as casual demo data.

## 5. Practical decisions and questions to resolve

1. Protect the Dhara regular-paper workstream. Attempt at most one shared task unless additional people explicitly own the others.
2. If choosing Task 2, settle the platform discrepancy and deadline timezone now, register one team, run the official format checker on a development submission, and keep original test/dev-test data outside all training indexes.
3. If choosing Task 1, settle external-data/model permissions and dataset licensing before designing augmentation. Keep script variants grouped during internal splitting and report per-form macro-F1 plus USR.
4. If choosing Task 3, the first urgent date is 1 December team-change closure. Validate recording consent, license, and scoring rules before collecting any data.
5. For the Dhara paper, confirm submission portal, exact reference/appendix allowances, checklist requirements, anonymity treatment of public repos, and any ARR route when the final instructions appear.
6. Prepare author accounts and a draft ACL PDF early. The general ACL format guidance supports format preparation, but does not create workshop-specific requirements absent from the CFP. [ACL formatting](https://acl-org.github.io/ACLPUB/formatting.html)
7. Do not assume ARR registration/reviewer obligations apply to a direct workshop submission. ARR itself says workshops may use their own process; BLP has not announced its ARR route. [ARR author guidance](https://aclrollingreview.org/authors)

No inference about acceptance likelihood is warranted from topic fit alone. Dataset validity, evaluation independence, a clear contribution beyond an app demo, honest limitations, and reproducibility will determine how persuasive Dhara's submission is.

Not checked: authenticated competition dashboards, submissions, inaccessible datathon rule pages, or organizer clarifications. Risk: task schedules and portal instructions may change; recheck before registration and every final upload.
