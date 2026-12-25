#!/usr/bin/env bash
# All BLP GPU jobs in order of value. Safe to stop and start again: finished runs are skipped.
#   bash scripts/run_gpu_jobs.sh            # jobs 1-4
#   LLM=Qwen/Qwen3.5-9B bash scripts/run_gpu_jobs.sh llm   # jobs 5-6, needs `vllm serve $LLM --port 8000` in another shell
# docs/research/GPU_JOBS.md explains what each job is for.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUTF8=1
runs=results/runs

once() {  # once <run-id> <command...>: skip a job whose frozen output already exists
  local id=$1; shift
  if [ -f "$runs/$id.json" ]; then echo "== $id exists, skipped"; else echo "== $id"; "$@"; fi
}

if [ "${1:-}" = "llm" ]; then
  : "${LLM:?set LLM to the model name that vllm serves}"
  tag=$(echo "$LLM" | tr 'A-Z' 'a-z' | sed -E 's/[^a-z0-9]+/_/g; s/^_|_$//g')
  python scripts/105_llm_jobs.py write_questions --model "$LLM"
  once "wording_or_demand_${tag}_v1" python scripts/101_wording_or_demand.py \
    --dhara-synthetic "data/interim/llm/train_llm__${tag}.jsonl" --device cuda --run-id "wording_or_demand_${tag}_v1"
  python scripts/105_llm_jobs.py closed_book --model "$LLM"
  once "closed_book_${tag}_v1" python scripts/105_llm_jobs.py score_closed_book --model "$LLM" --run-id "closed_book_${tag}_v1"
  exit
fi

# 1. Do the sections matter more than the wording for a really fine-tuned encoder too?
python scripts/104_finetune_query_encoder.py --smoke
once finetuned_query_encoder_v1 python scripts/104_finetune_query_encoder.py --run-id finetuned_query_encoder_v1
once finetuned_section_exposure_v1 python scripts/104_finetune_query_encoder.py \
  --pools section_disjoint section_overlap --run-id finetuned_section_exposure_v1

# 2. One encoder on all four benchmarks
python scripts/103_answered_before.py --fetch --encode --model BAAI/bge-m3 --device cuda
once answered_before_bge_m3_v1 python scripts/103_answered_before.py --model BAAI/bge-m3 --run-id answered_before_bge_m3_v1
once same_section_removed_bge_m3_v1 python scripts/108_same_section_removed.py --settings-from answered_before_bge_m3_v1 --run-id same_section_removed_bge_m3_v1
once close_questions_removed_bge_m3_v1 python scripts/109_close_questions_removed.py --settings-from answered_before_bge_m3_v1 --run-id close_questions_removed_bge_m3_v1
once published_benchmarks_bge_m3_v1 python scripts/107_published_benchmarks.py --model BAAI/bge-m3 --run-id published_benchmarks_bge_m3_v1

# 3. and 4. Other encoders on the Bangla corpus
index() {  # index <name> <model> <query prefix> <passage prefix>
  local out=models/index_$1_acttitle_v1
  [ -f "$out/embeddings.npy" ] || python scripts/77_build_dense_index_cpu.py --model "$2" --template acttitle --device cuda \
    --batch-size 64 --query-prefix "$3" --passage-prefix "$4" --out "$out"
  once "adapter_on_$1_v1" python scripts/100_answered_question_adapter.py --index "$out" --run-id "adapter_on_$1_v1"
}
index e5_large intfloat/multilingual-e5-large "query: " "passage: "
index qwen3_embedding_06b Qwen/Qwen3-Embedding-0.6B "Instruct: Given a question from a citizen of Bangladesh, retrieve the statute section that answers it
Query:" ""

# 1 again, with other seeds and other training pairs
for seed in 1 2; do
  once "finetuned_query_encoder_seed${seed}_v1" python scripts/104_finetune_query_encoder.py --seed "$seed" --run-id "finetuned_query_encoder_seed${seed}_v1"
  once "finetuned_section_exposure_seed${seed}_v1" python scripts/104_finetune_query_encoder.py \
    --pools section_disjoint section_overlap --seed "$seed" --run-id "finetuned_section_exposure_seed${seed}_v1"
done
