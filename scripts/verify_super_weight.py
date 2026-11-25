#!/usr/bin/env python3
"""Sanity-check script to verify Super Weight detection and collapse.

Can run on:
1. Real HuggingFace models on GPU (e.g. Mistral-7B, Qwen2.5-7B, Llama-3.1-8B).
2. Synthetic Transformer model locally (--dry-run or --synthetic) without GPU.

Measures perplexity / logit perturbation when ONLY the detected super weight coordinate is zeroed out.
"""

import argparse
import json
import os
import sys
import torch
import torch.nn as nn

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from beacon_sw.super_weight import (
    SuperWeightDetector,
    zero_out_super_weights,
    restore_super_weights,
    get_super_weights_for_model,
    REFERENCE_SUPER_WEIGHTS,
)
from beacon_sw.packer import resolve_device_map


def run_synthetic_verification():
    print("=== Running Synthetic Super-Weight Sanity Check ===")
    from tests.test_super_weight import TinyTransformer
    model = TinyTransformer(num_layers=4, hidden_dim=128, intermediate_dim=256)

    target_layer = 1
    target_row = 42
    target_col = 77
    with torch.no_grad():
        model.layers[target_layer].mlp.down_proj.weight[target_row, target_col] = 120.0
        model.layers[target_layer].mlp.up_proj.weight[target_col, :] *= 4.0
        model.layers[target_layer].mlp.gate_proj.weight[target_col, :] *= 4.0

    detector = SuperWeightDetector(model)
    dummy_input = torch.randint(0, 1000, (1, 32))
    detected = detector.detect(dummy_input, top_k=1)
    hit = detected[0]
    print(f"Detected top super weight: Layer {hit['layer']}, row={hit['row']}, col={hit['col']}, spike={hit['spike_score']:.2f}")

    assert hit["layer"] == target_layer and hit["row"] == target_row and hit["col"] == target_col, "Detection failed!"

    with torch.no_grad():
        base_logits = model(dummy_input)

    saved = zero_out_super_weights(model, [hit])
    with torch.no_grad():
        pert_logits = model(dummy_input)

    max_delta = (pert_logits - base_logits).abs().max().item()
    print(f"Logit max perturbation when zeroing super weight: {max_delta:.4f}")
    assert max_delta > 5.0, "Collapse verification failed!"

    restore_super_weights(model, saved)
    with torch.no_grad():
        rest_logits = model(dummy_input)
    restore_delta = (rest_logits - base_logits).abs().max().item()
    print(f"Restoration difference (must be 0.0): {restore_delta:.6e}")
    assert restore_delta == 0.0, "Restoration failed!"
    print("Synthetic verification: SUCCESS (100% PASS)\n")


def run_model_verification(model_name: str, device: str = "cuda"):
    print(f"=== Verifying Super Weight for {model_name} on {device} ===")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"Loading tokenizer & model {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    device_map = resolve_device_map(device)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map=device_map,
        low_cpu_mem_usage=True
    )

    dev = next(model.parameters()).device if hasattr(model, "parameters") else device
    prompt = "The key insight behind transformer architectures is"
    inputs = tokenizer(prompt, return_tensors="pt").to(dev)

    print("Running single-forward-pass Super Weight detection...")
    detector = SuperWeightDetector(model)
    detected = detector.detect(inputs["input_ids"], top_k=3)
    for i, d in enumerate(detected):
        print(f"  Rank {i+1}: Layer {d['layer']} [{d['row']}, {d['col']}] in {d['module']}, spike score: {d['spike_score']:.2f}")

    # Check alignment against reference
    ref = get_super_weights_for_model(model_name)
    if ref:
        ref_hit = ref[0]
        print(f"Reference coordinate for {model_name}: Layer {ref_hit['layer']} [{ref_hit['row']}, {ref_hit['col']}]")

    # Baseline text generation
    with torch.no_grad():
        base_out = model.generate(**inputs, max_new_tokens=30, do_sample=False)
        base_text = tokenizer.decode(base_out[0], skip_special_tokens=True)
    print(f"\n[Baseline Generation]:\n\"{base_text}\"\n")

    # Zero out super weight
    target_coord = detected[:1]
    saved = zero_out_super_weights(model, target_coord)
    print(f"Zeroed out coordinate: Layer {target_coord[0]['layer']} [{target_coord[0]['row']}, {target_coord[0]['col']}]")

    with torch.no_grad():
        pert_out = model.generate(**inputs, max_new_tokens=30, do_sample=False)
        pert_text = tokenizer.decode(pert_out[0], skip_special_tokens=True)
    print(f"[Collapsed Generation]:\n\"{pert_text}\"\n")

    # Restore
    restore_super_weights(model, saved)
    print("Restored super weight to original FP16 value.")

    # Free memory immediately to avoid OOM in subsequent cells/steps
    del model
    del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("Cleaned up model and VRAM cache.\n")


def main():
    parser = argparse.ArgumentParser(description="Super Weight Verification")
    parser.add_argument("--model", type=str, default="mistralai/Mistral-7B-v0.1", help="HuggingFace model ID")
    parser.add_argument("--dry-run", action="store_true", help="Run local synthetic verification without GPU")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.dry_run or not torch.cuda.is_available():
        print("Note: Running in dry-run / CPU synthetic mode.")
        run_synthetic_verification()
    else:
        run_model_verification(args.model, device=args.device)


if __name__ == "__main__":
    main()
