# GPU jobs for the BLP paper

For whoever has the university GPU. The main exploratory results already exist and ran on a laptop CPU. Start the full jobs after the team records agreement on legacy cross-validation in [section 7 of the plan](BLP_2027_TEAM_PLAN.md#7-rules). The 100 reserved articles are outside these jobs.

## Run

```bash
git clone https://github.com/polymathicX/Dhara && cd Dhara
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -c "import gzip, shutil; s=gzip.open('data/processed/corpus_v1.jsonl.gz','rb'); t=open('data/processed/corpus_v1.jsonl','xb'); shutil.copyfileobj(s,t); t.close(); s.close()"
python scripts/98_question_blind_control.py --fetch --run-id check_$(date +%s)   # downloads the benchmarks, about 7 MB
```

Copy these folders from Sarwad's machine. They are not in Git.

| Folder | Files needed |
|---|---|
| `models/index_bge_m3_acttitle_v1/` | `embeddings.npy`, `chunk_ids.json`, `manifest.json`, `probe_query_v2.npy` |
| `models/index_bge_m3_zeroshot_v1/` | `train_full_query.npy`, `train_full_query.fingerprint` |

Do not copy the files whose names start with `verbatim` or `advocate`. They were made from private newspaper text.

```bash
bash scripts/run_gpu_jobs.sh                      # jobs 1 to 4
pip install vllm && vllm serve Qwen/Qwen3.5-9B    # in a second shell, for jobs 5 and 6
LLM=Qwen/Qwen3.5-9B bash scripts/run_gpu_jobs.sh llm
```

The script skips finished runs, and an interrupted fine-tuning job continues from the last finished fold. Bring back `results/runs/*.json` and `data/interim/llm/`.

## What each job is for

| # | Job | Reviewer's question | Output |
|---|---|---|---|
| 1 | Fine-tune the question encoder on five training pools, 5 folds each. Every encoder is also scored with the votes of the adapter (`+votes`) | "Do sections matter more than wording only for your closed-form adapter?" | `finetuned_query_encoder_v1.json` |
| 1b | Fine-tune the same question encoder with either disjoint or partially overlapping training sections, using the same test folds and matched training budgets | "Does same-section supervision matter when the encoder learns directly, without answer votes?" | `finetuned_section_exposure_v1.json` |
| 2 | BGE-M3 on the Indian, Chinese and Belgian benchmarks, then the two removal experiments and the comparison with published results | "You compare benchmarks with different encoders." | `answered_before_bge_m3_v1.json`, `same_section_removed_bge_m3_v1.json`, `close_questions_removed_bge_m3_v1.json`, `published_benchmarks_bge_m3_v1.json` |
| 3 | multilingual-e5-large on the Bangla corpus | "Does it hold for another encoder?" | `adapter_on_e5_large_v1.json` |
| 4 | Qwen3-Embedding-0.6B on the Bangla corpus | The same, with a newer model | `adapter_on_qwen3_embedding_06b_v1.json` |
| 5 | An LLM writes citizen-style questions, for asked sections and for random ones | "Your synthetic questions are just badly written." | `wording_or_demand_<model>_v1.json` |
| 6 | The same LLM names the section from memory | "Why not simply ask an LLM?" | `closed_book_<model>_v1.json` |

Run jobs 1 and 1b first. If time is short, stop after job 2. At the end the script repeats jobs 1 and 1b with two other seeds.

### Matched section exposure in job 1b

Use the existing five source-case folds. In each fold, both training arms exclude the held cases and exclude exact normalized duplicates and any training question with character 5-gram Jaccard overlap of at least 0.3 with a held question. Build a section-disjoint arm from the remaining rows that share no designated provision with the held fold. For the overlap arm, replace up to half the disjoint rows within each label-cardinality stratum with a seeded sample of questions sharing at least one held provision. Both arms have identical question and positive-pair counts, and share the unswapped rows. The provision corpus, initialization, number of updates and test questions stay fixed.

The primary exploratory contrast is overlap minus disjoint Hit@10 at 200 updates with no answer votes. Report nDCG@10 and the votes-enabled scores as secondary analyses. Report the exposure count per fold, paired intervals over source cases, both arms against the frozen index, and results from all seeds completed. Training question selection changes alongside exposure, so limit the inference to this intervention and the legacy collection. The [CPU design check](../../results/runs/finetune_section_design_v1.json) records the counts before any fine-tuning scores exist.

```bash
python scripts/104_finetune_query_encoder.py --pools section_disjoint section_overlap --run-id finetuned_section_exposure_v1
```

## Before you trust a result

- **Job 1.** The steps, learning rate and temperature were fixed before any run. Report the 200-step checkpoint as the headline even if another one is better, and show all four.
- **Job 5.** Read 50 generated questions first. If many are not natural Bangla, or if they name the Act or a section, try another model before scoring.
- **Job 6.** Compare with Hit@5 of the retriever, because the model gives at most five answers.
- **All jobs.** The outcome goes in the paper whichever way it falls. If fine-tuning does not show that sections matter more than wording, the claim is limited to the closed-form adapter.

## Memory

Jobs 1 and 1b train the top 12 of 24 layers with batch size 16. If memory requires `--train-layers 6` or `--batch 8`, apply the same settings to both arms and use a new run ID. GPU duration remains unmeasured. There are 25 trainings per seed in job 1 and 10 in job 1b.
