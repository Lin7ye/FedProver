#!/bin/bash
# =============================================================================
# Bubble Experiment: End-to-End Verification (~30 minutes)
# =============================================================================
# Purpose: Verify the entire pipeline works:
#   1. Federated training (short run)
#   2. LeanSearch-PS retrieval service
#   3. Lean 4 model evaluation on FATE-M
#
# Key Parameters (aligned with paper):
#   - seq_length=8192
#   - rank=128
#
# Bubble Parameters (reduced for ~30 min):
#   - num_rounds=3 (instead of 500)
#   - dataset_sample=500 (instead of 56407)
#   - num_clients=2 (instead of 8)
# =============================================================================

set -e

# Fix setuptools/distutils compatibility for vllm
export SETUPTOOLS_USE_DISTUTILS=stdlib

echo "=========================================="
echo "Bubble Experiment: End-to-End Verification"
echo "=========================================="
echo ""

# ===== Step 1: Federated Training (~15 minutes) =====
echo "[Step 1/4] Starting federated training..."

# Core training parameters
lora_r=128           # Keep as paper
lora_alpha=256       # Keep as paper
seq_length=8192      # Keep as paper
batch_size=1         # Reduced for single GPU
gradient_accumulation_steps=8  # Effective batch = 8
num_clients=2        # Reduced for bubble
sample_clients=2     # All clients participate
num_poisoned_clients=0
num_rounds=3         # Reduced for bubble (~3 rounds)
max_steps=1          # 1 step per client per round
lr=1e-4
seed=2025
eval_interval=1

# Model and data paths
model_name_or_path="/HOME/sysu_qling/sysu_qling_3/HDD_POOL/tan/FedProver/model/Qwen2.5-Math-7B"
local_data_dir="/HOME/sysu_qling/sysu_qling_3/HDD_POOL/tan/FedProver/data/"
dataset_name="state_tactic_pairs"
dataset_sample=500   # Reduced for bubble
output_dir=/HOME/sysu_qling/sysu_qling_3/HDD_POOL/tan/FedProver/output/bubble

# GPU
gpu=0

# Federated learning
fed_alg="fedavg"
attack=None
split_strategy="iid"

mkdir -p /HOME/sysu_qling/sysu_qling_3/HDD_POOL/tan/FedProver/logs/bubble

echo "Training Parameters:"
echo "  LoRA rank: $lora_r"
echo "  LoRA alpha: $lora_alpha"
echo "  Sequence length: $seq_length"
echo "  Batch size: $batch_size (effective: $((batch_size * gradient_accumulation_steps)))"
echo "  Clients: $num_clients"
echo "  Rounds: $num_rounds"
echo "  Dataset sample: $dataset_sample"
echo ""

cd /HOME/sysu_qling/sysu_qling_3/HDD_POOL/tan/FedProver

CUDA_VISIBLE_DEVICES=$gpu python main_fed_sft_prover.py \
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
    2>&1 | tee logs/bubble/training.log

echo ""
echo "[Step 1/4] Training completed!"
echo ""

# ===== Step 2: Merge LoRA Weights (~2 minutes) =====
echo "[Step 2/4] Merging LoRA weights..."

# Find the latest checkpoint
CHECKPOINT_DIR=$(find $output_dir -name "checkpoint-*" -type d | sort -V | tail -1)
if [ -z "$CHECKPOINT_DIR" ]; then
    # If no checkpoint, use the final model
    CHECKPOINT_DIR=$output_dir
fi

MERGED_MODEL_DIR="/HOME/sysu_qling/sysu_qling_3/HDD_POOL/tan/FedProver/model/bubble_merged"

python merge_lora.py \
    --base_model $model_name_or_path \
    --lora_path $CHECKPOINT_DIR \
    --output_path $MERGED_MODEL_DIR

echo ""
echo "[Step 2/4] LoRA merge completed!"
echo ""

# ===== Step 3: Start LeanSearch-PS Server (~1 minute) =====
echo "[Step 3/4] Starting LeanSearch-PS server..."

# Start the server in background
cd /HOME/sysu_qling/sysu_qling_3/project/REAL-Prover/LeanSearch-PS-inference
python server.py &
LEANSEARCH_PID=$!
sleep 5  # Wait for server to start

echo "LeanSearch-PS server started (PID: $LEANSEARCH_PID)"
echo ""

# ===== Step 4: Run Evaluation (~10 minutes) =====
echo "[Step 4/4] Running evaluation on FATE-M..."

cd /HOME/sysu_qling/sysu_qling_3/HDD_POOL/tan/FedProver

# Update eval config with merged model path
cat > /tmp/fate_m_bubble.toml << EOF
info = "fate_m_bubble_test"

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
num_samples = 8         # Reduced for bubble (paper: 64)
max_depth = 8           # Reduced for bubble (paper: 128)
max_calls = 100         # Reduced for bubble (paper: 1024)
max_retries = 4         # Reduced for bubble (paper: 64)
max_nodes = 100         # Reduced for bubble (paper: 1024)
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

python -m experiment.run /tmp/fate_m_bubble.toml 2>&1 | tee logs/bubble/evaluation.log

echo ""
echo "=========================================="
echo "Bubble Experiment Completed!"
echo "=========================================="
echo ""
echo "Results:"
echo "  Training log: logs/bubble/training.log"
echo "  Evaluation log: logs/bubble/evaluation.log"
echo "  Merged model: $MERGED_MODEL_DIR"
echo ""

# Kill the LeanSearch server
kill $LEANSEARCH_PID 2>/dev/null || true
echo "LeanSearch server stopped."
