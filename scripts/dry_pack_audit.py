#!/usr/bin/env python3
"""Phase 3 Checkpoint: Dry-pack storage audit on Qwen2.5-7B, Mistral-7B, and Llama-3.1-8B.

Computes and prints exact byte-level breakdowns:
- Weight payload
- Metadata (scales & zero points)
- Protected core (16-bit)
- Sparse super-weight dictionary
- Biases
- Native embeddings & norms
- Total packed bytes & GB
- Percentage storage reduction vs Original BEACON
"""

import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from beacon_sw.packer import audit_packed_storage
from scripts.run_gpu_suite import solve_layer_bits


def run_dry_pack_audit():
    models = ["qwen-2.5-7b", "mistral-7b", "llama-3_1-8b"]
    tasks = ["sst2", "squad_v2", "gsm8k", "summarization"]

    with open("configs/beacon_sw/final.json") as f:
        final_cfg = json.load(f)

    print("=" * 85)
    print("                 PHASE 3: DRY-PACK STORAGE AUDIT CHECKPOINT")
    print("=" * 85)

    results = {}

    for model in models:
        with open(f"data/{model}__BOSESIR__audit.json") as f:
            bose_audit = json.load(f)

        sw_assigned, _ = solve_layer_bits(model, final_cfg)
        sw_audit = audit_packed_storage(
            model_key=model,
            assigned_bits=sw_assigned,
            block_size=final_cfg["block_size"],
            meta_dtype=final_cfg["meta_dtype"],
            protected_core_layers=final_cfg.get("protected_core_layers", 0),
            preserved_super_weights_count=6,
        )
        sw_gb = sw_audit["total_packed_gb"]

        orig_gb_list = []

        print(f"\n--- MODEL: {model.upper()} ---")

        for task in tasks:
            tdata = bose_audit["bosesir"][task]
            per_layer = tdata["per_layer"]
            n_core = len(tdata["core_layers"])

            orig_audit = audit_packed_storage(
                model_key=model,
                assigned_bits={
                    (l["layer_idx"], p.split(".")[-1]): b
                    for l in per_layer for p, b in l["assigned_bits_per_proj"].items()
                },
                block_size=128,
                meta_dtype="fp32",
                protected_core_layers=n_core,
                preserved_super_weights_count=0
            )
            orig_gb = orig_audit["total_packed_gb"]
            orig_gb_list.append(orig_gb)

            if task == "gsm8k":
                pct_saved = 100.0 * (orig_gb - sw_gb) / orig_gb
                print(f"Task: {task:12s} | Original: {orig_gb:.4f} GB | BEACON-SW: {sw_gb:.4f} GB | Saved: {pct_saved:.2f}%")
                print("  Byte Breakdown (BEACON-SW vs Original):")
                print(f"    Weight payload:       {sw_audit['weight_payload_bytes'] / 1e9:.4f} GB  (orig: {orig_audit['weight_payload_bytes'] / 1e9:.4f} GB)")
                print(f"    Metadata (scales+zp): {sw_audit['metadata_bytes'] / 1e9:.4f} GB  (orig: {orig_audit['metadata_bytes'] / 1e9:.4f} GB)")
                print(f"    Core layers (16-bit): {sw_audit['core_fp16_bytes'] / 1e9:.4f} GB  (orig: {orig_audit['core_fp16_bytes'] / 1e9:.4f} GB)")
                print(f"    Sparse super weights: {sw_audit['super_weight_dict_bytes']} bytes")
                print(f"    Biases:               {sw_audit['bias_bytes'] / 1e9:.4f} GB")
                print(f"    Embeddings & Norms:   {sw_audit['embeddings_and_norms_bytes'] / 1e9:.4f} GB")

        mean_orig = float(np.mean(orig_gb_list))
        mean_pct = 100.0 * (mean_orig - sw_gb) / mean_orig
        results[model] = {
            "orig_mean_gb": mean_orig,
            "sw_mean_gb": sw_gb,
            "mean_pct_saved": mean_pct
        }
        print(f"\n=> {model} Summary: Mean Original = {mean_orig:.3f} GB -> BEACON-SW = {sw_gb:.3f} GB | Reduction = {mean_pct:.2f}%")

    print("\n" + "=" * 85)
    print("                      CHECKPOINT VERIFICATION SUMMARY")
    print("=" * 85)
    all_passed = True
    for m, d in results.items():
        passed = d["mean_pct_saved"] >= 15.0
        if not passed:
            all_passed = False
        status = "PASSED (>= 15%)" if passed else "FAILED (< 15%)"
        print(f"  {m:18s}: {d['orig_mean_gb']:.3f} GB -> {d['sw_mean_gb']:.3f} GB (Reduction: {d['mean_pct_saved']:.2f}%) [{status}]")

    print("-" * 85)
    if all_passed:
        print("RESULT: ALL 7-8B MODELS ACHIEVE >= 15% STORAGE REDUCTION! CHECKPOINT PASSED.")
    else:
        print("RESULT: Some models did not hit >= 15%. Adjustment needed.")

    return results


if __name__ == "__main__":
    run_dry_pack_audit()
