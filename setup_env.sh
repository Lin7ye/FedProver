#!/bin/bash
# =============================================================================
# Environment Setup Script for FedProver
# =============================================================================
# This script sets up the complete environment for federated theorem proving
# =============================================================================

set -e  # Exit on error

echo "=========================================="
echo "FedProver Environment Setup"
echo "=========================================="

# Step 1: Create conda environment
echo ""
echo "[Step 1/6] Creating conda environment..."
conda create -n fedllm_prover python=3.10 -y
echo "Conda environment 'fedllm_prover' created."

# Activate environment
echo ""
echo "Please activate the environment before continuing:"
echo "  conda activate fedllm_prover"
echo ""
echo "Then run this script again, or continue manually."
echo ""

# Step 2: Install Python dependencies
echo "[Step 2/6] Installing Python dependencies..."
pip install torch==2.0.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install transformers==4.31.0
pip install peft==0.4.0
pip install accelerate==0.21.0
pip install datasets==2.13.0
pip install bitsandbytes==0.40.2
pip install trl==0.7.2
pip install deepspeed==0.13.1
pip install sentencepiece tqdm numpy pandas pyarrow
pip install vllm
pip install flask flask-cors
echo "Python dependencies installed."

# Step 3: Install Lean 4 (elan)
echo ""
echo "[Step 3/6] Installing Lean 4 (elan)..."
curl https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh -sSf | sh -s -- -y
source ~/.bashrc
elan toolchain install leanprover/lean:v4.16.0
echo "Lean 4 installed."

# Step 4: Clone and build Lean 4 dependencies
echo ""
echo "[Step 4/6] Cloning and building Lean 4 dependencies..."
mkdir -p /HOME/sysu_qling/sysu_qling_3/project/lean_deps
cd /HOME/sysu_qling/sysu_qling_3/project/lean_deps

# Clone jixia
echo "Cloning jixia..."
git clone https://github.com/frenzymath/jixia.git
cd jixia
lake build
cd ..

# Clone interactive
echo "Cloning interactive..."
git clone https://github.com/frenzymath/interactive.git
cd interactive
lake build
cd ..

# Clone lean_test_v4160
echo "Cloning lean_test_v4160..."
git clone https://github.com/frenzymath/lean_test_v4160.git
cd lean_test_v4160
lake build
cd ..

echo "Lean 4 dependencies built."

# Step 5: Create symbolic links
echo ""
echo "[Step 5/6] Creating symbolic links..."
cd /HOME/sysu_qling/sysu_qling_3/project/FedProver
ln -sf ../lean_deps/jixia .
ln -sf ../lean_deps/interactive .
ln -sf ../lean_deps/lean_test_v4160 .
echo "Symbolic links created."

# Step 6: Make scripts executable
echo ""
echo "[Step 6/6] Making scripts executable..."
chmod +x training_scripts/run_fed_sft_prover.sh
chmod +x eval_fate_m.sh
echo "Scripts made executable."

echo ""
echo "=========================================="
echo "Setup completed!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. Download Qwen2.5-Math-7B model"
echo "2. Update model path in training_scripts/run_fed_sft_prover.sh"
echo "3. Update model path in experiment/examples/fate_m_pass64.toml"
echo "4. Start LeanSearch-PS server"
echo "5. Run training: bash training_scripts/run_fed_sft_prover.sh"
echo "6. Merge LoRA: python merge_lora.py --base_model /path/to/Qwen2.5-Math-7B --lora_path /path/to/checkpoint --output_path /path/to/merged_model"
echo "7. Run evaluation: bash eval_fate_m.sh"
