# GPU jobs for the BLP paper

For whoever has the university GPU. The main results already exist and ran on a laptop CPU. These jobs answer questions a reviewer is likely to ask. None of them touches the 100 reserved articles.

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
| 2 | BGE-M3 on the Indian, Chinese and Belgian benchmarks, then the two removal experiments and the comparison with published results | "You compare benchmarks with different encoders." | `answered_before_bge_m3_v1.json`, `same_section_removed_bge_m3_v1.json`, `close_questions_removed_bge_m3_v1.json`, `published_benchmarks_bge_m3_v1.json` |
| 3 | multilingual-e5-large on the Bangla corpus | "Does it hold for another encoder?" | `adapter_on_e5_large_v1.json` |
| 4 | Qwen3-Embedding-0.6B on the Bangla corpus | The same, with a newer model | `adapter_on_qwen3_embedding_06b_v1.json` |
| 5 | An LLM writes citizen-style questions, for asked sections and for random ones | "Your synthetic questions are just badly written." | `wording_or_demand_<model>_v1.json` |
| 6 | The same LLM names the section from memory | "Why not simply ask an LLM?" | `closed_book_<model>_v1.json` |

Do them in this order. Job 1 matters most. If time is short, stop after job 2. At the end the script repeats job 1 with two other seeds.

## Before you trust a result

- **Job 1.** The steps, learning rate and temperature were fixed before any run. Report the 200-step checkpoint as the headline even if another one is better, and show all four.
- **Job 5.** Read 50 generated questions first. If many are not natural Bangla, or if they name the Act or a section, try another model before scoring.
- **Job 6.** Compare with Hit@5 of the retriever, because the model gives at most five answers.
- **All jobs.** The outcome goes in the paper whichever way it falls. If fine-tuning does not show that sections matter more than wording, the claim is limited to the closed-form adapter.

## Memory

Job 1 trains the top 12 of 24 layers with batch size 16. If the GPU runs out of memory, use `--train-layers 6` or `--batch 8` and note it in the log. The time has not been measured on a GPU yet. The first fold prints its duration, and there are 25 trainings per seed.
