"""
Merge LoRA weights into the base model for inference.
This script is used after federated training to create a full model for evaluation.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import argparse
import os


def merge_lora(base_model_path, lora_path, output_path):
    """
    Merge LoRA weights into the base model.

    Args:
        base_model_path: Path to the base model (e.g., Qwen2.5-Math-7B)
        lora_path: Path to the LoRA adapter (checkpoint directory)
        output_path: Path to save the merged model
    """
    print(f"Loading base model from: {base_model_path}")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    print(f"Loading LoRA adapter from: {lora_path}")
    model = PeftModel.from_pretrained(base_model, lora_path)

    print("Merging LoRA weights into base model...")
    model = model.merge_and_unload()

    print(f"Saving merged model to: {output_path}")
    os.makedirs(output_path, exist_ok=True)
    model.save_pretrained(output_path)

    # Also save the tokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    tokenizer.save_pretrained(output_path)

    print("Merge completed successfully!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge LoRA weights into base model")
    parser.add_argument("--base_model", type=str, required=True,
                        help="Path to the base model")
    parser.add_argument("--lora_path", type=str, required=True,
                        help="Path to the LoRA adapter checkpoint")
    parser.add_argument("--output_path", type=str, required=True,
                        help="Path to save the merged model")

    args = parser.parse_args()
    merge_lora(args.base_model, args.lora_path, args.output_path)
