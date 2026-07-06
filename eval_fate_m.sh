#!/bin/bash
# =============================================================================
# Evaluation Script for FATE-M Dataset (pass@64)
# =============================================================================
# This script evaluates the trained model on FATE-M dataset
# using the REAL-Prover evaluation framework with Lean 4
# =============================================================================

echo "Starting FATE-M evaluation (pass@64)..."
echo "Make sure you have:"
echo "1. Merged the LoRA weights into the base model"
echo "2. Updated the model path in experiment/examples/fate_m_pass64.toml"
echo "3. Built the Lean 4 dependencies (jixia, interactive, lean_test_v4160)"
echo "4. Started the LeanSearch-PS server"
echo ""

# Check if model path is updated
CONFIG_FILE="experiment/examples/fate_m_pass64.toml"
if grep -q "/path/to/merged_model" "$CONFIG_FILE"; then
    echo "ERROR: Please update the model path in $CONFIG_FILE"
    echo "Current placeholder: /path/to/merged_model"
    exit 1
fi

# Run evaluation
python -m experiment.run experiment/examples/fate_m_pass64.toml

echo "Evaluation completed!"
echo "Results will be saved in experiment/logs/"
