# FedProver: Federated Theorem Proving

This project integrates **OpenFedLLM** (federated learning framework) with **REAL-Prover** (retrieval-augmented theorem prover) to enable federated training of theorem provers without label poisoning.

## Overview

- **Training**: Federated learning on `state_tactic_pairs` dataset (~55k samples)
- **Evaluation**: pass@64 on FATE-M dataset using Lean 4
- **Base Model**: Qwen2.5-Math-7B
- **Key Parameters**: rank=128, seq_length=8192 (aligned with REAL-Prover paper)

## Project Structure

```
FedProver/
├── config.py                      # Unified configuration (fixed task_type)
├── main_fed_sft_prover.py        # Federated training entry point
├── merge_lora.py                 # LoRA merging script
├── setup_env.sh                  # Environment setup script
├── requirements.txt              # Python dependencies
├── data/
│   ├── state_tactic_pairs.parquet  # Training data
│   └── fate_m.jsonl               # Evaluation data
├── federated_learning/           # Federated learning module (from OpenFedLLM)
├── utils/                        # Utility functions
├── manager/                      # Proof manager (from REAL-Prover)
├── util/                         # Utility functions
├── experiment/                   # Evaluation experiments
├── training_scripts/             # Training scripts
├── conf/                         # Configuration for evaluation
├── jixia/ -> lean_deps/jixia     # Lean 4 dependency (symlink)
├── interactive/ -> lean_deps/interactive
└── lean_test_v4160/ -> lean_deps/lean_test_v4160
```

## Quick Start

### 1. Environment Setup

```bash
# Create conda environment
conda create -n fedllm_prover python=3.10 -y
conda activate fedllm_prover

# Run setup script
bash setup_env.sh
```

### 2. Update Configuration

Update the following paths in the configuration files:

- `training_scripts/run_fed_sft_prover.sh`: `model_name_or_path`
- `conf/config.py`: `PROVER_MODEL_PATH`, `LEAN_TEST_PATH`, `LEAN_ENV_PATH`
- `experiment/examples/fate_m_pass64.toml`: `prover_model_path`

### 3. Training

```bash
# Run federated training
bash training_scripts/run_fed_sft_prover.sh
```

### 4. Merge LoRA Weights

```bash
# Merge LoRA into base model
python merge_lora.py \
    --base_model /path/to/Qwen2.5-Math-7B \
    --lora_path /path/to/checkpoint \
    --output_path /path/to/merged_model
```

### 5. Evaluation

```bash
# Start LeanSearch-PS server (required for retrieval)
cd ../REAL-Prover/LeanSearch-PS-inference
python server.py &

# Run evaluation
bash eval_fate_m.sh
```

## Key Differences from Original Projects

### From OpenFedLLM
- Fixed `task_type` from `SEQ_CLS` to `CAUSAL_LM` (critical for text generation)
- Removed `modules_to_save=["score"]` (not needed for causal LM)
- Set `num_poisoned_clients=0` and `attack=None` (no label poisoning)

### From REAL-Prover
- Integrated federated learning for distributed training
- Uses OpenFedLLM's LoRA training pipeline
- Maintains Lean 4 evaluation framework

## Training Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `peft_lora_r` | 128 | LoRA rank (aligned with paper) |
| `peft_lora_alpha` | 256 | LoRA alpha (2x rank) |
| `seq_length` | 8192 | Sequence length (aligned with paper) |
| `batch_size` | 2 | Per-device batch size |
| `num_clients` | 8 | Number of federated clients |
| `num_rounds` | 500 | Number of federated rounds |
| `fed_alg` | fedavg | Federated averaging algorithm |
| `attack` | None | No label poisoning |

## Evaluation Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `num_samples` | 64 | pass@64 |
| `max_depth` | 128 | Maximum proof search depth |
| `max_calls` | 1024 | Maximum LLM inference calls |
| `max_retries` | 64 | Retries per problem |
| `temperature` | 1.5 | Sampling temperature |
| `top_p` | 0.9 | Nucleus sampling |

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{ye2024openfedllm,
  title={Openfedllm: Training large language models on decentralized private data via federated learning},
  author={Ye, Rui and Wang, Wenhao and Chai, Jingyi and Li, Dihan and Li, Zexi and Xu, Yinda and Du, Yaxin and Wang, Yanfeng and Chen, Siheng},
  booktitle={Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining},
  pages={6137--6147},
  year={2024}
}

@article{frenzymath2025realprover,
  title={REAL-Prover: Retrieval Augmented Lean Prover for Mathematical Reasoning},
  author={FrenzyMath},
  journal={arXiv preprint arXiv:2505.20613},
  year={2025}
}
```
