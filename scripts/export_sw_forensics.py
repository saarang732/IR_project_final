#!/usr/bin/env python3
"""Track 5 (Naitik): read-only per-layer bit-allocation forensics.

Compares Original BEACON (logged BOSESIR allocations, p_floor=2, 16-bit core)
against BEACON-SW (configs/beacon_sw/final.json, p_floor=3, core dissolved)
for Qwen2.5-7B, Mistral-7B, and Llama-3.1-8B.

Reads only: data/*__BOSESIR__audit.json, data/*__M2__audit.json (via packer),
configs/beacon_sw/final.json. Writes only: results/beacon_sw/layer_bit_forensics.json.
No GPU, no model weights, no accuracy metrics.
"""

import collections
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from common import load  # noqa: E402
from run_gpu_suite import solve_layer_bits  # noqa: E402
from beacon_sw.packer import audit_packed_storage  # noqa: E402

MODELS = ["qwen-2.5-7b", "mistral-7b", "llama-3_1-8b"]
TASKS = ["sst2", "squad_v2", "gsm8k", "summarization"]
ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")
SW_TOP_K = 6  # matches preserved_super_weights_count=6 in scripts/run_gpu_suite.py
OUT_PATH = os.path.join(ROOT, "results", "beacon_sw", "layer_bit_forensics.json")


def _summarize(assigned, n_layers):
    """assigned: {(layer_idx, proj): bits} -> histogram + per-layer + mean stats."""
    proj_hist = collections.Counter(int(b) for b in assigned.values())
    per_layer = []
    for l in range(n_layers):
        mlp_b = sorted({int(assigned[(l, p)]) for p in MLP})
        attn_b = sorted({int(assigned[(l, p)]) for p in ATTN})
        per_layer.append({"layer": l, "mlp_bits": mlp_b[0] if len(mlp_b) == 1 else mlp_b,
                          "attn_bits": attn_b[0] if len(attn_b) == 1 else attn_b})
    mlp_bits = [assigned[(l, p)] for l in range(n_layers) for p in MLP]
    attn_bits = [assigned[(l, p)] for l in range(n_layers) for p in ATTN]
    mlp_q = [b for b in mlp_bits if b < 16]
    attn_q = [b for b in attn_bits if b < 16]
    return {
        "proj_bit_histogram": {str(k): v for k, v in sorted(proj_hist.items())},
        "n_layers_16bit_core": sum(1 for r in per_layer if r["mlp_bits"] == 16),
        "n_layers_3bit_mlp": sum(1 for l in range(n_layers) if any(assigned[(l, p)] == 3 for p in MLP)),
        "n_projs_3bit": proj_hist.get(3, 0),
        "n_projs_below_4bit": sum(v for k, v in proj_hist.items() if k < 4),
        "mean_mlp_bits_quantized_layers": float(np.mean(mlp_q)) if mlp_q else None,
        "mean_attn_bits_quantized_layers": float(np.mean(attn_q)) if attn_q else None,
        "mean_mlp_bits_incl_core": float(np.mean(mlp_bits)),
        "mean_attn_bits_incl_core": float(np.mean(attn_bits)),
        "per_layer": per_layer,
    }


def _storage(audit):
    keys = ("weight_payload_bytes", "metadata_bytes", "core_fp16_bytes", "super_weight_dict_bytes",
            "bias_bytes", "embeddings_and_norms_bytes", "total_packed_bytes", "total_packed_gb",
            "effective_avg_bits_per_weight")
    return {k: audit[k] for k in keys}


def main():
    with open(os.path.join(ROOT, "configs", "beacon_sw", "final.json")) as f:
        cfg = json.load(f)

    report = {
        "_meta": {
            "generated_by": "scripts/export_sw_forensics.py",
            "beacon_sw_config": cfg,
            "beacon_sw_super_weights_top_k": SW_TOP_K,
            "original_storage_config": {"block_size": 128, "meta_dtype": "fp32",
                                        "protected_core_layers": "len(core_layers) per task"},
            "notes": [
                "Original BEACON allocations are the logged per-task BOSESIR allocations (read verbatim).",
                "BEACON-SW allocation comes from run_gpu_suite.solve_layer_bits (sst2 energies, task-independent).",
                "Storage figures are exact packed-byte accounting via beacon_sw.packer.audit_packed_storage.",
                "No accuracy metrics are computed or reported here.",
            ],
        }
    }

    for m in MODELS:
        audit = load(m, "BOSESIR", audit=True)["bosesir"]
        sw_assigned, sw_solver = solve_layer_bits(m, cfg)
        n_layers = 1 + max(l for l, _ in sw_assigned)
        sw_audit = audit_packed_storage(
            model_key=m, assigned_bits=sw_assigned, block_size=cfg["block_size"],
            meta_dtype=cfg["meta_dtype"], protected_core_layers=cfg["protected_core_layers"],
            preserved_super_weights_count=SW_TOP_K)

        orig_by_task = {}
        for t in TASKS:
            per_layer = audit[t]["per_layer"]
            assigned = {(r["layer_idx"], p.split(".")[-1]): int(b)
                        for r in per_layer for p, b in r["assigned_bits_per_proj"].items()}
            o_audit = audit_packed_storage(
                model_key=m, assigned_bits=assigned, block_size=128, meta_dtype="fp32",
                protected_core_layers=len(audit[t]["core_layers"]), preserved_super_weights_count=0)
            orig_by_task[t] = {
                "core_layers": audit[t]["core_layers"],
                "N_F": audit[t]["N_F"],
                "mu": audit[t]["mu"],
                **_summarize(assigned, n_layers),
                "storage": _storage(o_audit),
            }

        orig_mean_gb = float(np.mean([orig_by_task[t]["storage"]["total_packed_gb"] for t in TASKS]))
        sw_gb = sw_audit["total_packed_gb"]
        report[m] = {
            "n_layers": n_layers,
            "original_beacon_by_task": orig_by_task,
            "beacon_sw": {"solver": sw_solver, **_summarize(sw_assigned, n_layers),
                          "storage": _storage(sw_audit)},
            "shift_summary": {
                "orig_3bit_mlp_layers_by_task": {t: orig_by_task[t]["n_layers_3bit_mlp"] for t in TASKS},
                "sw_3bit_mlp_layers": _summarize(sw_assigned, n_layers)["n_layers_3bit_mlp"],
                "orig_core_fp16_gb_by_task": {t: orig_by_task[t]["storage"]["core_fp16_bytes"] / 1e9 for t in TASKS},
                "sw_core_fp16_gb": sw_audit["core_fp16_bytes"] / 1e9,
                "orig_mean_total_gb_over_tasks": orig_mean_gb,
                "sw_total_gb": sw_gb,
                "pct_saved_vs_orig_mean": 100.0 * (orig_mean_gb - sw_gb) / orig_mean_gb,
            },
        }

        s = report[m]["shift_summary"]
        print(f"\n=== {m} ({n_layers} layers) ===")
        for t in TASKS:
            o = orig_by_task[t]
            print(f"  Orig BEACON [{t:13s}] proj bits {o['proj_bit_histogram']} | 3-bit MLP layers: "
                  f"{o['n_layers_3bit_mlp']:2d} | core: {o['core_layers']} "
                  f"({o['storage']['core_fp16_bytes'] / 1e9:.4f} GB) | total {o['storage']['total_packed_gb']:.4f} GB")
        b = report[m]["beacon_sw"]
        print(f"  BEACON-SW                   proj bits {b['proj_bit_histogram']} | 3-bit MLP layers: "
              f"{b['n_layers_3bit_mlp']:2d} | core: 0 ({sw_audit['core_fp16_bytes'] / 1e9:.4f} GB) | "
              f"total {sw_gb:.4f} GB ({sw_audit['effective_avg_bits_per_weight']:.2f} b/w)")
        print(f"  Mean MLP bits (quantized): orig gsm8k {orig_by_task['gsm8k']['mean_mlp_bits_quantized_layers']:.3f}"
              f" -> SW {b['mean_mlp_bits_quantized_layers']:.3f} | SW dict: {sw_audit['super_weight_dict_bytes']} bytes")
        print(f"  Storage: orig mean {s['orig_mean_total_gb_over_tasks']:.4f} GB -> SW {sw_gb:.4f} GB "
              f"({s['pct_saved_vs_orig_mean']:.2f}% saved)")

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved {os.path.relpath(OUT_PATH, ROOT)}")


if __name__ == "__main__":
    main()
