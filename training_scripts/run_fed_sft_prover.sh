#!/bin/bash
# =============================================================================
# Federated SFT Training Script for REAL-Prover
# =============================================================================
# This script trains a theorem prover using federated learning on state-tactic pairs
# No label poisoning is used (attack=None, num_poisoned_clients=0)
# Parameters aligned with REAL-Prover paper: rank=128, seq_length=8192
# =============================================================================

# Core training parameters (aligned with paper)
lora_r=128
lora_alpha=256
seq_length=8192
batch_size=2
gradient_accumulation_steps=1
num_clients=8
sample_clients=8
num_poisoned_clients=0   # No label poisoning
num_rounds=500
max_steps=1
lr=1e-4
seed=2025
eval_interval=10

# Model and data paths
model_name_or_path="/HOME/sysu_qling/sysu_qling_3/HDD_POOL/tan/FedProver/model/Qwen2.5-Math-7B"
local_data_dir="./data/"
dataset_name="state_tactic_pairs"
dataset_sample=56407
output_dir=./output

# GPU configuration - single 120GB GPU
gpu=0

# Federated learning algorithm
fed_alg="fedavg"
attack=None  # No attack - clean federated learning

# Split strategy
split_strategy="iid"

# Create log directory
mkdir -p logs/sft_prover

# Run federated training
log_file=logs/sft_prover/Qwen2.5-Math-7B_fedavg_no_poisoning.log

echo "Starting federated training for REAL-Prover..."
echo "Parameters:"
echo "  LoRA rank: $lora_r"
echo "  LoRA alpha: $lora_alpha"
echo "  Sequence length: $seq_length"
echo "  Batch size: $batch_size"
echo "  Number of clients: $num_clients"
echo "  Number of poisoned clients: $num_poisoned_clients"
echo "  Attack: $attack"
echo "  Rounds: $num_rounds"
echo ""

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
    2>&1 | tee "$log_file"

echo "Training completed!"
echo "Logs saved to: $log_file"
