# FedProver: Federated Theorem Proving

This project integrates **OpenFedLLM** (federated learning framework) with **REAL-Prover** (retrieval-augmented theorem prover) to enable federated training of theorem provers without label poisoning.

## Overview

- **Training**: Federated learning on `state_tactic_pairs` dataset (~56k samples, from REAL-Prover paper)
- **Evaluation**: pass@64 on FATE-M / ProofNet / miniF2F datasets using Lean 4
- **Base Model**: Qwen2.5-Math-7B
- **Key Parameters**: `rank=128`, `seq_length=8192` (aligned with REAL-Prover paper)

## Project Structure

```
FedProver/
├── config.py                      # Unified configuration
├── main_fed_sft_prover.py        # Federated training entry point
├── merge_lora.py                 # LoRA merging script
├── setup_env.sh                  # Environment setup script
├── requirements.txt              # Python dependencies
├── data/
│   ├── state_tactic_pairs.parquet  # Training data (~56k state-tactic pairs)
│   ├── fate_m.jsonl               # FATE-M evaluation data (141 problems)
│   └── minif2f_test.jsonl         # miniF2F test data
├── federated_learning/           # Federated learning module (from OpenFedLLM)
│   ├── fed_global.py             # Global model aggregation (FedAvg)
│   ├── fed_local_sft.py          # Local SFT training
│   ├── fed_local_dpo.py          # Local DPO training
│   ├── attacks.py                # Label poisoning attacks (disabled)
│   └── split_dataset.py          # Dataset partitioning
├── manager/                      # Proof manager (from REAL-Prover)
│   ├── service/                  # Batch/pipeline evaluation services
│   ├── search/                   # Proof search algorithms (BestFirst, Beam, MCTS)
│   ├── thirdparty/               # Interactive, LeanSearch, Generator, Verifier
│   └── struct/                   # Proof state data structures
├── experiment/                   # Evaluation entry points
│   └── examples/                 # TOML configs for FATE-M / miniF2F
├── util/                         # Common utilities
├── utils/                        # Dataset processing & templates
├── conf/                         # Evaluation configuration
└── training_scripts/             # Shell scripts for training
    ├── run_fed_sft_prover.sh     # Full training (500 rounds, 8 clients)
    ├── run_smoke_v2.sh           # End-to-end smoke test (~2h)
    └── run_bubble_experiment.sh  # Quick validation (~30min)
```

## Prerequisites

### 1. Conda Environment

```bash
conda create -n fedllm_prover python=3.10 -y
conda activate fedllm_prover
bash setup_env.sh
```

### 2. Lean 4 Dependencies

The project requires three Lean 4 dependencies compiled with `leanprover/lean4:v4.16.0`:

- **[jixia](https://github.com/frenzymath/jixia)** — Lean analysis toolkit
- **[interactive](https://github.com/frenzymath/interactive)** — Interactive tactic environment
- **[lean_test_v4160](https://github.com/frenzymath/lean_test_v4160)** — Lean test workspace (includes Mathlib)

```bash
# Recommended directory layout:
# root/
#   ├── FedProver/       # <-- this project
#   ├── lean_deps/
#   │   ├── jixia/
#   │   ├── interactive/
#   │   └── lean_test_v4160/
```

The evaluation config in `conf/config.py` expects the following:

```python
LEAN_TEST_PATH = '/path/to/lean_test_v4160'        # Lean workspace with Mathlib
LEAN_ENV_PATH = os.path.expanduser("~/.elan/bin")  # Elan/Lean binaries

# interactive paths (for Lean tactic execution)
analyzer_path = Path("/path/to/lean_deps/jixia/.lake/build/bin/jixia")
interactive_path = Path("/path/to/lean_deps/interactive")
build_path = Path("/path/to/lean_deps/interactive/.lake/build")
```

### 3. LeanSearch-PS Retrieval Server (for Evaluation)

Download and start the premise retrieval server:

```bash
# 1. Clone and install
pip install transformers==4.52.4 faiss-gpu==1.12 flask

# 2. Download models (from HuggingFace)
#    - FrenzyMath/LeanSearch-PS (LoRA adapter for e5-mistral-7b-instruct)
#    - FrenzyMath/LeanSearch-PS-faiss (FAISS index + answers.json)
#    - intfloat/e5-mistral-7b-instruct (base embedding model)

# 3. Configure LeanSearch-PS-inference/conf/config.py
INDEX_PATH = "/path/to/LeanSearch-PS-faiss.index"
TOKENIZER_PATH = "/path/to/e5-mistral-7b-instruct"
MODEL_PATH = "/path/to/e5-mistral-7b-instruct"
ANSWER_PATH = "/path/to/answers.json"

# 4. Start server (GPU recommended, ~14GB VRAM)
cd /path/to/LeanSearch-PS-inference
TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 python3 server.py &

# 5. Verify
curl -s -X POST http://localhost:8080/retrieve_premises \
  -H "Content-Type: application/json" \
  -d '{"query":"G : Type u_1\n⊢ a * b = c","num":2}'
```

### 4. GPU Requirements

| Component | VRAM | Note |
|-----------|------|------|
| LeanSearch-PS (e5-mistral-7b) | ~14 GB | Only during evaluation |
| Qwen2.5-Math-7B (vLLM) | ~14 GB + KV cache ~24 GB | `gpu_memory_utilization=0.5` |
| Training (LoRA) | ~16 GB | Base model + LoRA adapters |
| **Total (eval mode)** | **~63 GB** | On A800 80GB, 17GB headroom |

## Quick Start

### Full Training (500 rounds, ~50h on A800)

```bash
bash training_scripts/run_fed_sft_prover.sh
```

### Smoke Test v2 (End-to-End, ~2h)

This validates the entire pipeline with full dataset but reduced rounds:

```bash
bash training_scripts/run_smoke_v2.sh
```

The script automatically:
1. **Step 1**: Trains for 35 rounds × 8 clients on full ~56k dataset
2. **Step 2**: Merges LoRA weights into base model
3. **Step 3**: Starts LeanSearch-PS (if not running)
4. **Step 4**: Evaluates on FATE-M (141 problems, pass@8)

### Manual Steps

#### Training

```bash
CUDA_VISIBLE_DEVICES=0 python main_fed_sft_prover.py \
    --learning_rate 1e-4 \
    --model_name_or_path /path/to/Qwen2.5-Math-7B \
    --local_data_dir ./data/ \
    --dataset_name state_tactic_pairs \
    --dataset_sample 56407 \
    --fed_alg fedavg \
    --num_clients 8 --sample_clients 8 \
    --num_poisoned_clients 0 \
    --max_steps 1 --num_rounds 500 \
    --batch_size 2 --gradient_accumulation_steps 1 \
    --seq_length 8192 \
    --peft_lora_r 128 --peft_lora_alpha 256 \
    --use_peft --trust_remote_code True \
    --output_dir ./output \
    --attack None --split_strategy iid \
    --seed 2025 --eval_interval 10 \
    --template qwen
```

#### Merge LoRA

```bash
python merge_lora.py \
    --base_model /path/to/Qwen2.5-Math-7B \
    --lora_path /path/to/checkpoint-final \
    --output_path /path/to/merged_model
```

#### Evaluation

```bash
# 1. Ensure LeanSearch-PS server is running
# 2. Update model path in TOML config
python -m experiment.run experiment/examples/fate_m_pass64.toml
```

## Configuration Reference

### Training Parameters (`training_scripts/run_fed_sft_prover.sh`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `lora_r` | 128 | LoRA rank (aligned with REAL-Prover paper) |
| `lora_alpha` | 256 | LoRA alpha (2× rank) |
| `seq_length` | 8192 | Sequence length (aligned with paper) |
| `batch_size` | 2 | Per-device batch size |
| `num_clients` | 8 | Number of federated clients |
| `num_rounds` | 500 | Federated rounds |
| `max_steps` | 1 | Steps per client per round |
| `learning_rate` | 1e-4 | Peak learning rate |
| `dataset_sample` | 56407 | Training samples (0 = full dataset) |

### Evaluation Parameters (`conf/config.py`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `GPU_MEMORY_UTILIZATION` | 0.5 | vLLM GPU memory cap (for A800 80GB) |
| `VLLM_MAX_MODEL_LEN` | 4096 | Max sequence length for vLLM |
| `NUM_SAMPLES` | 64 | pass@64 sampling |
| `MAX_DEPTH` | 128 | Max proof search depth |
| `MAX_CALLS` | 1024 | Max LLM calls per problem |
| `MAX_RETRIES` | 64 | Retries per problem |
| `USE_RETRIEVAL` | True | Enable LeanSearch-PS retrieval |

## Training Monitor

```bash
# Training progress
tail -f logs/smoke_v2/training.log

# GPU usage
watch -n 10 nvidia-smi

# Check loss trend
grep "train_loss" logs/smoke_v2/training.log | tail -10
```

## Evaluation Results

Results are saved in `experiment/logs/YYYY-MM-DD/`:

```bash
# Overall result
cat experiment/logs/2026-07-06/*/result.txt

# Detailed per-problem results
ls experiment/logs/2026-07-06/*/generated/

# Individual proof attempt
cat experiment/logs/2026-07-06/*/generated/1597/1597_0.json | python3 -m json.tool
```

---

## Troubleshooting & Known Issues

### 1. CUDA Out of Memory (OOM)

**Error:**
```
torch.OutOfMemoryError: CUDA out of memory. GPU 0 has a total capacity of 79.33 GiB...
```

**Root Cause:** vLLM default `gpu_memory_utilization=0.9` allocates 72GB, leaving insufficient room for LeanSearch-PS (~14GB).

**Solution:** Set explicit GPU memory limits:
```python
# conf/config.py
GPU_MEMORY_UTILIZATION = 0.5      # vLLM uses ≤40GB on 80GB GPU
VLLM_MAX_MODEL_LEN = 4096          # Limit sequence length
```

**Check zombies:** Old GPU processes can hold VRAM even after death:
```bash
# Kill everything
kill -9 $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)
sleep 10
nvidia-smi    # Should show low usage
```

---

### 2. Interactive Returns `None` for `get_next_problem()`

**Error:** `get_next_problem: None at 0.2s` — the evaluator immediately exits without finding any theorems.

**Root Cause:** The `subprocess.Popen` was missing `stderr=subprocess.PIPE`. When stderr inherited the parent's file descriptor, it could cause the `interactive` binary to hang or silently fail during initialization.

**Fix:**
```python
# manager/thirdparty/interactive.py
self.proc = subprocess.Popen(
    args,
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,   # ← Added this
    cwd=root,
)
```

---

### 3. Interactive Process Leak (Zombie Processes)

**Error:** `interactive` subprocesses accumulate over time, consuming memory and file descriptors.

**Root Cause:** The `Interactive` class had no `close()` method, and `process_one()` in `base_service.py` never cleaned up the subprocess.

**Fix:**
```python
# manager/thirdparty/interactive.py — Add close() method
def close(self):
    try:
        self.proc.stdin.close()
        self.proc.terminate()
        self.proc.wait(timeout=5)
    except Exception:
        self.proc.kill()
        self.proc.wait()
```

```python
# manager/service/base_service.py — Call close() after each problem
results.append((decl, search, copy.copy(generator)))
interactive.close()          # ← Added
test_file.unlink()
return results
```

---

### 4. `RecursionError: maximum recursion depth exceeded`

**Error:**
```
RecursionError: maximum recursion depth exceeded while calling a Python object
```
Occurred around Round 29 during training.

**Root Cause:** PyTorch model forward calls with LoRA adapters can exceed Python's default recursion limit (1000) in deep computation graphs.

**Fix:**
```python
# main_fed_sft_prover.py
import sys
sys.setrecursionlimit(10000)    # ← Add at top of file
```

---

### 5. `setuptools` / `distutils` Compatibility Error

**Error:**
```
RuntimeError: Failed to import transformers.processing_utils ...
AssertionError: distutils
```

**Root Cause:** Newer setuptools versions (≥60) deprecated the bundled distutils, causing conflicts with Python 3.10's stdlib distutils when vLLM or transformers try to import it.

**Solution — set environment variable:**
```bash
export SETUPTOOLS_USE_DISTUTILS=stdlib
# Or prepend to commands:
SETUPTOOLS_USE_DISTUTILS=stdlib python3 -m experiment.run config.toml
```

---

### 6. stdout Pipe Buffering (Missing Log Output)

**Error:** Commands with `nohup` + `| tee` produce no output for minutes because the subprocess buffers stdout.

**Solution:** Use unbuffered Python output and direct file redirect:
```bash
# ❌ BAD: piped output causes buffering
nohup python -m experiment.run config.toml 2>&1 | tee log.txt &

# ✅ GOOD: unbuffered Python + direct redirect
export PYTHONUNBUFFERED=1
nohup python3 -u -m experiment.run config.toml > log.txt 2>&1 &
```

---

### 7. Stale GPU Processes After Crash

**Problem:** When vLLM or the experiment process is killed with SIGKILL, orphan GPU processes hold VRAM. `nvidia-smi --query-compute-apps` shows `[Not Found]` entries.

**Solution:**
```bash
# Find and kill GPU processes
kill -9 $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)

# If still stuck, wait ~30s for driver cleanup
sleep 30 && nvidia-smi
```

---

### 8. Loss Does Not Decrease / Model Generates Garbage

**Observation:** Training loss plateaus at ~0.9-1.7, and the model outputs nonsense tactics like `"longervative compress"` instead of valid Lean tactics.

**Root Cause:** Training with only 500 samples (bubble experiment) or 35 rounds (smoke test) is insufficient to learn Lean tactic generation. The full 500-round × 8-client training (~50h) is required for meaningful results.

**Expected:**
- REAL-Prover paper reports: ProofNet 23.7% pass@64, FATE-M 56.7% pass@64
- Smoke test (35 rounds): expected near-0% accuracy (too few rounds)
- Full training (500 rounds): should approach paper-level results

---

### 9. LeanSearch-PS Server Network File System Slow Loading

**Problem:** Loading the FAISS index (3.9GB) and e5-mistral model (13GB) from network/Lustre filesystem takes 2-3 minutes.

**Observation:**
```
Loading checkpoint shards: 50% | 1/2 [01:01<01:01, 61.02s/it]
```

**This is expected.** The process is blocking on `cl_sync_io_wait` (Lustre sync I/O). Wait patiently — it will complete once the data is cached locally.

---

### 10. Lean 4 Toolchain Mismatch

**Error:** `error: no such release: 'leanprover-lean-v4.16.0'`

**Root Cause:** Missing Lean 4.16.0 toolchain. The project requires `leanprover/lean4:v4.16.0`.

**Solution:**
```bash
elan install leanprover/lean4:v4.16.0
# Or download the pre-built release
```

---

## Key Differences from OpenFedLLM

- **Fixed `task_type`**: Changed from `SEQ_CLS` to `CAUSAL_LM` — critical for text generation (theorem proving requires generating tactic text, not classifying).
- **Removed `modules_to_save=["score"]`**: Not needed for causal LM training.
- **Disabled attacks**: `num_poisoned_clients=0`, `attack=None`.

## Key Differences from REAL-Prover

- **Federated training**: Distributed training across multiple "clients" via OpenFedLLM's pipeline.
- **LoRA fine-tuning**: Uses PEFT/LoRA instead of full fine-tuning.
- **Interactive subprocess fix**: Added `stderr=PIPE` and `close()` to prevent subprocess leaks and hang.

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
