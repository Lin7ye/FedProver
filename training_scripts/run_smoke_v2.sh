#!/bin/bash
# =============================================================================
# FedProver Smoke Test v2 - Full Dataset (~55k), End-to-End
# =============================================================================
# Target: ~2 hours total
#   1. Federated training (~50-60 min): full dataset (56407), 8 clients, 35 rounds
#   2. LoRA merge (~2 min)
#   3. FATE-M evaluation (~25-30 min): pass@8 with bubble search params
# =============================================================================
# Key Parameters (kept from paper):
#   - seq_length=8192
#   - lora_rank=128
#   - lora_alpha=256
# =============================================================================

set -e

export SETUPTOOLS_USE_DISTUTILS=stdlib

echo "=========================================="
echo "FedProver Smoke Test v2"
echo "Full Dataset (~55k) + End-to-End Eval"
echo "=========================================="
echo ""

TIMESTAMP=$(date +%H%M)
cd /XYFS01/HDD_POOL/sysu_qling/sysu_qling_3/tan/FedProver

# ===== Step 1: Federated Training (~50-60 min) =====
echo "[Step 1/3] Starting federated training..."

lora_r=128
lora_alpha=256
seq_length=8192
batch_size=2
gradient_accumulation_steps=1
num_clients=8
sample_clients=8
num_poisoned_clients=0
num_rounds=35          # Reduced to fit ~2h (paper: 500)
max_steps=1
lr=1e-4
seed=2025
eval_interval=5        # Evaluate every 5 rounds

model_name_or_path="/XYFS01/HDD_POOL/sysu_qling/sysu_qling_3/tan/FedProver/model/Qwen2.5-Math-7B"
local_data_dir="/XYFS01/HDD_POOL/sysu_qling/sysu_qling_3/tan/FedProver/data/"
dataset_name="state_tactic_pairs"
dataset_sample=56407   # Full dataset
output_dir=/XYFS01/HDD_POOL/sysu_qling/sysu_qling_3/tan/FedProver/output/smoke_v2

gpu=0
fed_alg="fedavg"
attack=None
split_strategy="iid"

mkdir -p /XYFS01/HDD_POOL/sysu_qling/sysu_qling_3/tan/FedProver/logs/smoke_v2

echo "Training Parameters:"
echo "  LoRA rank: $lora_r"
echo "  LoRA alpha: $lora_alpha"
echo "  Sequence length: $seq_length"
echo "  Batch size: $batch_size"
echo "  Clients: $num_clients"
echo "  Rounds: $num_rounds"
echo "  Dataset samples: $dataset_sample"
echo "  Total steps: $((num_rounds * num_clients * max_steps))"
echo ""

export PYTHONUNBUFFERED=1

CUDA_VISIBLE_DEVICES=$gpu python -u main_fed_sft_prover.py \
    --learning_rate $lr \
    --model_name_or_path $model_name_or_path \
    --local_data_dir $local_data_dir \
    --dataset_name $dataset_name \
    --dataset_sample $dataset_sample \
    --fed_alg $fed_alg \
    --num_clients $num_clients \
    --sample_clients $sample_clients \
    --num_poisoned_clients $num_poisoned_clients \
    --max_steps $max_steps \
    --num_rounds $num_rounds \
    --batch_size $batch_size \
    --gradient_accumulation_steps $gradient_accumulation_steps \
    --seq_length $seq_length \
    --peft_lora_r $lora_r \
    --peft_lora_alpha $lora_alpha \
    --use_peft \
    --trust_remote_code True \
    --output_dir $output_dir \
    --attack $attack \
    --split_strategy $split_strategy \
    --seed $seed \
    --eval_interval $eval_interval \
    --template "qwen" \
    > /XYFS01/HDD_POOL/sysu_qling/sysu_qling_3/tan/FedProver/logs/smoke_v2/training.log 2>&1

echo ""
echo "[Step 1/3] Training completed!"
echo "Last 10 losses:"
grep "loss" /XYFS01/HDD_POOL/sysu_qling/sysu_qling_3/tan/FedProver/logs/smoke_v2/training.log | tail -10
echo ""

# ===== Step 2: Merge LoRA Weights (~2 min) =====
echo "[Step 2/3] Merging LoRA weights..."

CHECKPOINT_DIR=$(find $output_dir -name "checkpoint-final" -type d | sort -V | tail -1)
if [ -z "$CHECKPOINT_DIR" ]; then
    CHECKPOINT_DIR=$(find $output_dir -name "checkpoint-*" -type d | sort -V | tail -1)
fi
echo "Using checkpoint: $CHECKPOINT_DIR"

MERGED_MODEL_DIR="/XYFS01/HDD_POOL/sysu_qling/sysu_qling_3/tan/FedProver/model/smoke_v2_merged"
rm -rf $MERGED_MODEL_DIR

python3 merge_lora.py \
    --base_model $model_name_or_path \
    --lora_path $CHECKPOINT_DIR \
    --output_path $MERGED_MODEL_DIR

echo ""
echo "[Step 2/3] LoRA merge completed!"
echo ""

# ===== Step 3: Evaluation (~25-30 min) =====
echo "[Step 3/3] Starting FATE-M evaluation..."

# Check if LeanSearch-PS server is running
if ! curl -s --max-time 3 http://localhost:8080/retrieve_premises -X POST \
  -H "Content-Type: application/json" -d '{"query":"test","num":1}' > /dev/null 2>&1; then
    echo "Starting LeanSearch-PS server..."
    cd /HOME/sysu_qling/sysu_qling_3/project/REAL-Prover/LeanSearch-PS-inference
    TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 python3 -u server.py > /tmp/retrieval_server.log 2>&1 &
    LEANSEARCH_PID=$!
    echo "Waiting for retrieval server (~1-2 min)..."
    while true; do
        if curl -s --max-time 5 http://localhost:8080/retrieve_premises -X POST \
          -H "Content-Type: application/json" -d '{"query":"test","num":1}' > /dev/null 2>&1; then
            echo "✓ Retrieval server ready!"
            break
        fi
        echo -n "."
        sleep 10
    done
else
    echo "✓ Retrieval server already running"
fi

cd /XYFS01/HDD_POOL/sysu_qling/sysu_qling_3/tan/FedProver

# Create or update eval config
cat > /tmp/smoke_v2_eval.toml << EOF
info = "smoke_v2_fate_m"

[model]
prover_model_id = "realprover"
prover_model_path = "$MERGED_MODEL_DIR"
prover_model_params = { temperature = 1.5, max_tokens = 256, top_p = 0.9, logprobs = 1 }
is_incontext = true
template = 'qwen'
use_retrieval = true

[data]
data_id = "fate_m"
data_path = "data/fate_m.jsonl"

[search]
num_samples = 8         # Reduced for smoke test (paper: 64)
max_depth = 8           # Reduced for smoke test (paper: 128)
max_calls = 100         # Reduced for smoke test (paper: 1024)
max_retries = 4         # Reduced for smoke test (paper: 64)
max_nodes = 100         # Reduced for smoke test (paper: 1024)
abandon_if_contain = ["sorry", "admit", "apply?"]

[beam_search_params]
use_beam_search = false
beam_width = 3

[mcts_params]
use_mcts_search = false
sim_depth = 0
c_puct = 10.0
c_score = 1.0
c_expansion_fail_penalty = 30.0
max_root_expansion = 5
EOF

export SETUPTOOLS_USE_DISTUTILS=stdlib
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

python3 -u -m experiment.run /tmp/smoke_v2_eval.toml > /XYFS01/HDD_POOL/sysu_qling/sysu_qling_3/tan/FedProver/logs/smoke_v2/evaluation.log 2>&1
EVAL_EXIT=$?
echo "Evaluation exit code: $EVAL_EXIT"

echo ""
echo "=========================================="
echo "Smoke Test v2 Completed!"
echo "=========================================="
echo ""
echo "Results:"
echo "  Training log: logs/smoke_v2/training.log"
echo "  Evaluation log: logs/smoke_v2/evaluation.log"
echo "  Merged model: $MERGED_MODEL_DIR"
echo ""
echo "=== Final Result ==="
cat /XYFS01/HDD_POOL/sysu_qling/sysu_qling_3/tan/FedProver/experiment/logs/2026-07-06/smoke_v2_fate_m-fate_m-8-100-*/result.txt 2>/dev/null || echo "(result file will be generated during eval)"
