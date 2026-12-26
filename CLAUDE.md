# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## BLP 2027 research handoff

For a request naming **Sarwad, Sorup or Sifat**, or work on the BLP paper, read [docs/research/HANDOFF.md](docs/research/HANDOFF.md) first and follow the named member's workstream. The [December team plan](docs/research/BLP_2027_TEAM_PLAN.md) defines the current research question, experiments and milestones. Update the member's workstream log with validated outputs and the next task. The historical coursework specification below remains useful for implementation details.

The paper asks what a statute retriever learns from answered questions: to turn everyday language into law, or mostly which sections people need (scripts 98 to 114, [plan version 3](docs/research/BLP_2027_TEAM_PLAN.md), proposed and awaiting the team's agreement). The finding so far: most new questions need a section that already answered an earlier question, the gain disappears without those earlier questions, and synthetic questions are mostly about other sections. Sections matter more than wording when there are few questions. With 2,000 the order depends on the learner. The earlier paired cue study (C0–C3, CF, E0 in `configs/blp_cue_study_v2.json`) is optional now. Before proposing an experiment, check [the novelty matrix](docs/research/BLP_2027_NOVELTY_MATRIX.md) and section 2 of the plan. Already measured, with no gain: equal-weight BM25 fusion, Qwen reranking, translating the question to English, formal rewriting, predicted-Act centroids, extracting only the question sentence, splitting into sentences, and synthetic questions about sections nobody asks for.

## Project status

The course system is finished and served by the Gradio demo. Current work is the BLP 2027 paper. Two older documents explain the original design:

- [docs/Dhara_Proposal.md](docs/Dhara_Proposal.md): problem framing, scope, evaluation plan, ethics.
- [docs/Dhara_Implementation_Guide.md](docs/Dhara_Implementation_Guide.md): schemas and per-phase detail. `§` references below point here. Its file layout and script numbers are out of date; [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md) lists the real scripts and marks superseded ones.

## What Dhara is

A Bangla legal retrieval system: a plain-Bangla citizen question in, the exact law **section (ধারা)** plus its citation out. The original claim was that a *lexical gap* separates citizen phrasing from legal Bangla and that fine-tuning closes it. The September 2026 rescoring did not support the second half: v6 is within noise of its template-matched zero-shot control. A small adapter fitted on answered questions does raise retrieval a lot, but only for sections that people have asked about before. Evaluation integrity outranks model performance in every tradeoff.

Corpus source: the bdlaws portal (structured HTML, no OCR). The scope rule is **frequency in ordinary civilian life**, not tidy legal taxonomy: cover the law people actually collide with. Confirmed domains are family, land, labour, consumer, **cybercrime**, and constitutional; further daily-life domains are under active expansion (see [DECISIONS.md](DECISIONS.md)). The frozen corpus has 39,484 chunks, 35,938 provisions and 1,227 Acts.

## Architecture

**Serving path** (`src/app/app.py` → `src/dhara/service.py`): question → `normalize.light` → BGE-m3 v6 bi-encoder → cosine over a prebuilt index → provisions with citations, or abstention below the thresholds in `configs/abstention.json`. There is no reranker in the served path. `DHARA_ANSWERED=1` switches on the answered-question adapter (`src/dhara/adapter.py`): it ranks the whole list and marks results that the plain retriever would not have shown, while the plain retriever still decides confidence and abstention. It is off by default because the demo's example questions are in its training data. `Dhara.load()` runs once per process. The domain classifier and tagger (`insights.py`) are display only and never affect ranking.

**Research path**: scripts read a frozen index (`embeddings.npy`, `chunk_ids.json`, `manifest.json`), rank chunks, collapse them to provisions, and write one JSON per run with `per_query`. `scripts/78_unified_benchmark.py` holds the older shared scoring functions, which later scripts import by path. `src/dhara/provision_eval.py` is the fast version used from script 98 on; it gives the same numbers and adds intervals that resample source cases. An index is only valid with the document template in its manifest; `models/index_bge_m3_acttitle_v1` is the zero-shot control for the BLP study.

**BM25 runs alongside as the reported lexical floor, not as a fused input:** equal-weight RRF measured *worse* than dense alone on the full corpus (R@10 0.216 vs 0.324) because BM25 returns 0% relevant candidates on the 60% of questions whose gold answer is an English-only Act, so half of every fused score is noise. Weighted, dense-dominant fusion is an open ablation, not the default (DECISIONS.md 2026-08-31). Never filter candidates by predicted intent: a wrong prediction silently destroys retrieval.

**The course build was organised by syllabus topic.** [docs/PIPELINE.md](docs/PIPELINE.md) explains why each stage exists.

| Topic | Artifact | Job in the system |
|---|---|---|
| 0 | `build_pretrained_embedding_matrix()`, Word2Vec vs general vectors | embedding matrix every RNN below starts from; NN-table is a result |
| 1 | NB + LogReg on TF-IDF, `VanillaRNNClassifier`, `StackedBiLSTMClassifier` | predict `domain`; generative vs discriminative on identical features |
| 2 | `BiRNNSequenceLabeler` | tag ACT / SECTION_NO / LEGAL_TERM / PARTY — extracts "১০৩ ধারা" to boost that provision |
| 3 | `StackedLSTMLanguageModel` | **measuring instrument**: perplexity on colloquial vs formal quantifies the register gap without a retriever |
| 4 | `Seq2SeqTranslation` | dropped after R@10 collapsed to 0; code removed (DECISIONS.md 2026-09-19) |
| 5 | fine-tuned pretrained transformers only | no transformer is written from scratch — Topic 0 answers "explain your embeddings" |

**What the supervisor actually requires** (written guidance, recorded in DECISIONS.md): classification is **not** mandatory — "you are not bound to do classification works, it's an open ended project." The supervised core is the retrieval fine-tuning itself (contrastive learning on labelled question→provision pairs). Topics 1–4 are syllabus demonstrations that earn their place, not requirements. One of generative/discriminative is enough (we keep both; NB is ~20 lines). No GUI required beyond a clear input→output box. Unsupervised clustering "can add value". Data collection **must** be documented.

Two checkpoints, two jobs: `csebuetnlp/banglabert` for classification (ELECTRA, strongest Bangla-specific, needs its own normalizer); a **multilingual** sentence encoder for retrieval, because retrieval must reach the English-only Acts that a Bangla-only model cannot represent.

**BM25 stays but is one row in one table.** It is a TF-IDF-family ranking function, not a language model. It exists because a neural result with no non-neural floor is unpublishable, and because its specific failure — it cannot match a Bangla question to an English provision at all — is one of the things this project measures. Use the dev-tuned `k1=0.9, b=0.4` (`scripts/26_eval_bm25.py`), not the defaults still in `configs/models.yaml`. Compare a fine-tuned model only with a zero-shot index built from the same document template.

## What is not in a fresh clone

`models/` (indexes and weights), `data/raw/`, `data/external/`, `data/interim/` and the unzipped corpus are git-ignored. `data/interim/` holds verbatim newspaper text and private question variants; never commit it or quote it in a public file. Restore the corpus once:

```bash
python -c "import gzip, shutil; s=gzip.open('data/processed/corpus_v1.jsonl.gz','rb'); t=open('data/processed/corpus_v1.jsonl','xb'); shutil.copyfileobj(s,t); t.close(); s.close()"
python scripts/92_fetch_mahadi_control.py     # pinned external control questions
```

## Commands

Run everything from the repository root. On Windows set `PYTHONUTF8=1`, or printing Bangla fails with `UnicodeEncodeError`.

```bash
pip install -r requirements.txt
pip install git+https://github.com/csebuetnlp/normalizer   # only for BanglaBERT

python -m pytest -q                                        # all tests, no models needed
python -m pytest -q tests/test_metrics.py                  # one file
python -m pytest -q tests/test_cue_study.py -k holm        # one test

python -m src.app.app                                      # demo; needs models/ locally

# BLP study, on a CPU in minutes; needs models/index_bge_m3_acttitle_v1
python scripts/98_question_blind_control.py --fetch --run-id <new_id>   # fixed list on four benchmarks
python scripts/100_answered_question_adapter.py --run-id <new_id>       # adapter, controls, limits
python scripts/101_wording_or_demand.py --run-id <new_id>               # sections or wording, Dhara and ILSIC
python scripts/103_answered_before.py --run-id <new_id>                 # four collections; first --fetch, then --encode
python scripts/108_same_section_removed.py --run-id <new_id>            # same questions without their section in training
python scripts/109_close_questions_removed.py --run-id <new_id>         # same questions without their closest training questions
python scripts/112_audit_demand_method.py --run-id <new_id>             # method audit, 30 minutes
python scripts/114_audit_followup.py --run-id <new_id>                  # wording on asked against other sections, 5 minutes
python scripts/107_published_benchmarks.py --run-id <new_id>            # against published BSARD and STARD results
python scripts/106_demand_tables.py                                     # result table and figures from the runs
bash scripts/run_gpu_jobs.sh                                            # GPU jobs, see docs/research/GPU_JOBS.md

# score any index on the legacy 480 questions, with paired intervals
python scripts/78_unified_benchmark.py --system a=models/<index> --system b=models/<index> \
    --compare a:b --run-id <new_id>
```

There is no linter or build step. Run outputs are frozen, and scripts from 78 on refuse to overwrite `results/runs/*.json`, so choose a new run ID. Numbers 70–73, 77 and 78 are each used by two scripts, so refer to scripts by full name. Fine-tuning needs a GPU and runs from `notebooks/`.

## Non-negotiable rules

These come from the guide and are the ones most likely to be violated by an agent moving fast.

**Gold set isolation.** `gold_test_v1.jsonl` is touched exactly once, at the end. Never for debugging, never for "just checking." `assert_no_leakage` in `scripts/16_split_training.py` checks training splits and must fail loudly. The legacy 480 questions have been scored many times, so treat every result on them as exploratory. Plan version 3 proposes to use those 480 as training data under cross-validation, which is an exception to this rule and needs the team's agreement (DECISIONS.md 2026-12-25). Two sets are reserved for the BLP study, and their scripts refuse to score them until `method_locked` is true: the 100 `reserved` advocate articles (`scripts/102_score_reserved_articles.py`) and the `future_evaluation` partition (`scripts/97_run_cue_study.py`).

**The gold set is human-adjudicated, and the candidate list is lexical on purpose.** 200 questions. An agent may propose candidates but never decides the answer — otherwise the evaluation measures agreement with the same model family that wrote the training questions, and the headline claim becomes circular. Candidates come from **BM25**, not from a dense model: that biases the gold set toward provisions a lexical retriever can find, which makes the project's own thesis *harder* to prove. 15 questions are annotated with no candidate list at all, to measure how often the BM25 list missed the true answer; that miss rate is reported. Every gold question records `annotation_mode` ∈ {`assisted`, `unaided`} and `source` ∈ {`mined`, `authored`} — an authored question honestly labelled is fine, an authored question passed off as mined is not.

**Agreement is measured, not skipped.** With one annotator, inter-annotator κ does not exist; 30 questions are re-annotated blind after a gap and reported as intra-annotator (test–retest) reliability. When a second annotator joins, they double-annotate 50 and both numbers are reported. "We did not measure agreement" is the answer that costs marks and reviewers.

**Differences are claimed only with a confidence interval.** At 200 gold questions the 95% CI on Recall@5 is roughly ±7 points, so adjacent rungs will sometimes be indistinguishable. `metrics.py` provides a **paired bootstrap over `per_query`** and every rung-to-rung comparison reports the CI on the difference. A rung pair honestly reported as within noise reads as more credible, not less. Never narrate a bar chart as if the gaps were all real.

**Split by chunk, not by question.** All synthetic questions generated from chunk X go to the same split, or near-duplicates leak across train/dev.

**Freeze then version.** `corpus_v1.jsonl` never changes after Week 3. A needed fix becomes `corpus_v2.jsonl` and every affected result is re-run or explicitly labelled.

**Two normalization levels, and they are not interchangeable** (§4.5). `normalize.light()` — NFC, ZWNJ strip, whitespace — feeds transformers. `normalize.aggressive()` — plus ZWJ strip, Bangla→ASCII digits, punctuation padding, lowercasing — feeds BM25/Word2Vec/TF-IDF. Applying aggressive normalization to transformer input is a real, measurable performance loss. Digit normalization (১২৩ ↔ 123) is load-bearing here because section numbers appear in both forms.

**Two text fields, deliberately** (§4.4). The UI shows `text_raw` — the law as printed. Models consume `text_bn`. Never display normalized text to a Bangla reader.

**E5 prefixes.** If the checkpoint is from the E5 family, `"query: "` and `"passage: "` prefixes must be applied at index time and query time, in both the zero-shot and fine-tuned runs. Omitting them silently cripples the baseline and invalidates the comparison.

**Hard negatives come from ranks 5–30**, not 1–4. The top few are often relevant-but-unlabelled; training against them teaches the model that correct answers are wrong.

**No hand-typed numbers.** Every number in the report comes from a `results/runs/*.json` emitted by a script. Notebooks are for looking at things only. Every run JSON includes `per_query` — error analysis and significance testing need it and regenerating it later means re-running everything.

**Risk tier drives presentation, never retrieval.** Every domain in `configs/domains.yaml` carries `risk_tier` ∈ {high, medium, low}. For high-tier domains — family, cybercrime, constitutional, criminal procedure, women & children — the UI leads with a legal-aid referral **above** the retrieved provisions, and the abstention threshold is raised. Ranking logic is identical across tiers; only framing and the threshold change. Do not let risk tier filter or reorder candidates.

**Mined questions: verbatim stays local, paraphrase ships.** Newspaper legal-advice columns are copyrighted. Every mined question stores `source_url`, `text_verbatim` (git-ignored, never released), and `text_bn` — a paraphrase preserving register while changing wording — plus a `paraphrased` boolean. The public dataset carries the paraphrase, the URL, and the provision label only.

**Every output carries a citation, and the system must be able to abstain.** A score threshold, calibrated on the deliberately-included unanswerable gold questions, below which it says it has no confident match. Prefer false abstentions over false confidence.

## Code contracts (§12.2)

Three interfaces are frozen and everything else builds against them:

- `Retriever` in `src/dhara/retrievers/base.py` — `index(chunks)` and `search(query, k) -> list[tuple[chunk_id, score]]` sorted descending. Metrics are computed on provisions, not chunks, so collapse chunk rankings by `provision_id` first.
- `Chunk` dataclass in `src/dhara/schema.py` — imported everywhere, never redefined locally. Metadata *is* the citation, so schema completeness is a correctness requirement.
- `normalize.light` / `normalize.aggressive` — single source of truth. Do not write a local variant; divergent normalization produces irreproducible numbers.

`R@k` in `metrics.py` and in run JSONs means any-hit success. In prose write it as Hit@k, and keep Recall@k for the fraction of designated provisions found (`Recall@10` in script 78). Do not change `metrics.py`; older reports depend on it.

## Working conventions

**`DECISIONS.md` is maintained from day one.** Every non-obvious choice gets date, decision, reason. It is the raw material for the methodology chapter, and it cannot be reconstructed retroactively.

**Unit-test `normalize.py` and `metrics.py`.** Normalization bugs are invisible — text looks fine and retrieval is quietly several points worse.

**Scraping conduct is part of the spec**, not politeness: archive raw HTML before parsing, 1.5–2s delay, honest identifying User-Agent, resumable (check file existence before fetch), record `crawl_date` per document.

Work on a topic branch such as `blp/sarwad/<task>` and open a pull request to `master` for one teammate's review. Do not add an AI co-author line to commits; AI assistance is disclosed in the paper instead.

## Known traps (§13.2)

- Fine-tuned model barely beats zero-shot → synthetic questions lexically overlap their source sections. Run the overlap audit (§5.3); this is the single most common cause of a null result here.
- Human training questions show no gain → check the split. If no test section occurs in training, a gain is impossible by construction. That is why v6 looked flat. Report both cases separately.
- A method trained on real questions looks spectacular → compare it with a fixed list of the most common sections, with popularity alone and with a vote of the nearest training questions, and fit it again without the training questions about the same section (script 108) and without the closest ones (script 109). On the 480 questions the fixed list beats frozen BGE-M3.
- A conclusion about what training data lacks → check it with more than one learner and with several draws of the training set. "Wording hardly matters" held for a linear adapter and failed for a better one (DECISIONS.md 2026-12-25).
- nDCG or average precision above 1 → sections with equal scores share a rank in `provision_eval.py`. This is known and stays (DECISIONS.md 2026-12-27).
- v6 scores high on the 480 questions → 408 of them were in its training data.
- Implausibly high retrieval numbers → gold leakage, or split by question instead of chunk.
- Dense model much worse than expected → missing E5 prefixes, or aggressive normalization on transformer input.
- Demo feels frozen → model reloaded per request instead of once at module level.
- Word2Vec neighbours look like nonsense → expected at 200k–400k words. Report it as a corpus-size finding; do not hide it.

- A "format only" query change shows no effect → BGE-m3's tokenizer turns line breaks into spaces, so the input is identical.
- A query-expansion method looks spectacular → check that the added text does not come from the gold label. This happened once and was retracted (DECISIONS.md 2026-09-19).

Honest negative results are worth more here than fudged positive ones, and that applies to code changes too: do not "fix" a disappointing number by changing what is measured.

## Ethics constraints in code

This is an information-retrieval tool, **not legal advice** — stated in the UI, the abstract, and the limitations section. Repealed/omitted sections are dropped from the corpus (retrieving one would be actual harm) and the dropped count is recorded. Crawl date is displayed. Mined real questions are stripped of names, phone numbers, NID numbers, and addresses before they enter the dataset.

## Agent skills

### Issue tracker

Issues and specs live as markdown files under `.scratch/<feature-slug>/` in this repo — not GitHub Issues. See `docs/agents/issue-tracker.md`.

### Triage labels

The five canonical roles, each label string equal to its name (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`), recorded as a `Status:` line in each issue file. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `CONTEXT.md` at the repo root holds the vocabulary; `docs/adr/` is created when first needed. See `docs/agents/domain.md`.
