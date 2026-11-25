"""Phase 4: Solver Counterfactuals and Config Selection.

Executes zero-cost sweeps over logged energy landscapes across:
- Floor p in {2, 3} (quanta 2 = 3-bit, quanta 3 = 4-bit)
- Ceiling c in {5, 7} (quanta 5 = 6-bit, quanta 7 = 8-bit)
- Budget fraction rho in {0.35, 0.40, 0.45, 0.50}
- Block size in {128, 256, 512}
- Metadata dtype in {"fp32", "fp16"}
Computes exact packed GB and effective bpw, selects top candidates, and exports configs.
"""

import json
import os
import sys
from typing import Dict, List, Any, Tuple
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from common import load, bose_solve, QUANTA_TO_BITS, MODELS, TASKS
from beacon_sw.packer import audit_packed_storage


def run_counterfactual_sweep(
    models: List[str] = ["qwen-2.5-7b", "mistral-7b", "llama-3_1-8b"],
    tasks: List[str] = ["sst2", "squad_v2", "gsm8k", "summarization"],
    p_floors: List[int] = [3],
    c_ceilings: List[int] = [5, 7],
    rhos: List[float] = [0.35, 0.40, 0.45, 0.50],
    block_sizes: List[int] = [128, 256, 512],
    meta_dtypes: List[str] = ["fp32", "fp16"]
) -> List[Dict[str, Any]]:
    """Runs zero-cost sweep on logged data and returns list of candidate results."""
    records = []

    for c_cap in c_ceilings:
        for p_floor in p_floors:
            for rho in rhos:
                for b_size in block_sizes:
                    for m_dtype in meta_dtypes:
                        model_stats = {}
                        all_hit_15 = True

                        for model in models:
                            orig_bose = load(model, "BOSESIR")
                            orig_gb = np.mean([orig_bose["bosesir"][t]["weights_gb"] for t in tasks])

                            au = load(model, "BOSESIR", audit=True)
                            sw_gbs = []
                            sw_bpws = []

                            for t in tasks:
                                pl = au["bosesir"][t]["per_layer"]
                                L = len(pl)
                                E_all = np.array([r["energy_E_l"] for r in pl], float)

                                c_vec = np.full(L, c_cap, float)
                                p_vec = np.full(L, p_floor, float)
                                NF = rho * c_vec.sum()
                                n, mu = bose_solve(E_all, c_vec, p_vec, NF, TB=1.0)
                                q = np.clip(np.round(n), p_floor, c_cap).astype(int)

                                assigned = {}
                                for l_idx, qi in enumerate(q):
                                    mlp_b = QUANTA_TO_BITS[int(qi)]
                                    attn_b = max(4, mlp_b)
                                    for pr in ["q_proj", "k_proj", "v_proj", "o_proj"]:
                                        assigned[(l_idx, pr)] = attn_b
                                    for pr in ["gate_proj", "up_proj", "down_proj"]:
                                        assigned[(l_idx, pr)] = mlp_b

                                audit = audit_packed_storage(
                                    model_key=model,
                                    assigned_bits=assigned,
                                    block_size=b_size,
                                    meta_dtype=m_dtype,
                                    protected_core_layers=0,
                                    preserved_super_weights_count=2
                                )
                                sw_gbs.append(audit["total_packed_gb"])
                                sw_bpws.append(audit["effective_avg_bits_per_weight"])

                            mean_sw_gb = float(np.mean(sw_gbs))
                            mean_bpw = float(np.mean(sw_bpws))
                            pct_saved = 100.0 * (orig_gb - mean_sw_gb) / orig_gb

                            if pct_saved < 15.0:
                                all_hit_15 = False

                            model_stats[model] = {
                                "orig_gb": orig_gb,
                                "sw_gb": mean_sw_gb,
                                "pct_saved": pct_saved,
                                "bpw": mean_bpw
                            }

                        record = {
                            "config": {
                                "p_floor": p_floor,
                                "c_ceiling": c_cap,
                                "rho": rho,
                                "block_size": b_size,
                                "meta_dtype": m_dtype,
                                "protected_core_layers": 0,
                                "preserve_super_weights": True,
                                "outlier_clip": None,
                                "clip_threshold": 99.95
                            },
                            "all_hit_15": all_hit_15,
                            "models": model_stats
                        }
                        records.append(record)

    return records


def select_top_candidates(records: List[Dict[str, Any]], top_n: int = 3) -> List[Dict[str, Any]]:
    """Filters configs meeting >= 15% reduction on all 7-8B models, sorted by storage and quality."""
    valid = [r for r in records if r["all_hit_15"]]

    # Score: we want floor p=3 (4-bit), larger block (lower metadata), and reasonable budget
    # Sort by average pct saved descending
    for r in valid:
        r["avg_pct_saved"] = float(np.mean([m["pct_saved"] for m in r["models"].values()]))
        r["qwen_saved"] = r["models"]["qwen-2.5-7b"]["pct_saved"]

    # Prefer configs hitting >= 15% on Qwen while keeping block_size=128 (proven zero-degradation RTN fidelity)
    valid.sort(
        key=lambda x: (
            x["qwen_saved"] >= 15.0,
            x["config"]["block_size"] == 128,
            x["config"]["meta_dtype"] == "fp16",
            x["config"]["c_ceiling"],
            x["config"]["rho"],
        ),
        reverse=True,
    )
    return valid[:top_n]


def freeze_final_config(selected_config: Dict[str, Any], output_path: str = "configs/beacon_sw/final.json"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(selected_config, f, indent=2)
    print(f"Frozen final BEACON-SW configuration to {output_path}")


if __name__ == "__main__":
    records = run_counterfactual_sweep()
    top_candidates = select_top_candidates(records)

    print("=" * 80)
    print("               TOP CANDIDATE BEACON-SW CONFIGURATIONS")
    print("=" * 80)
    for i, cand in enumerate(top_candidates):
        cfg = cand["config"]
        print(f"\n[Candidate {i+1}]: p={cfg['p_floor']}, c={cfg['c_ceiling']}, rho={cfg['rho']}, "
              f"block={cfg['block_size']}, meta={cfg['meta_dtype']}")
        for m, s in cand["models"].items():
            print(f"  {m:18s}: {s['orig_gb']:.3f} GB -> {s['sw_gb']:.3f} GB (Saved {s['pct_saved']:.2f}%, {s['bpw']:.2f} bpw)")

    # The chosen primary config:
    # Floor p=3 (4-bit MLP floor eliminates 3-bit collapse)
    # Ceiling c=5 (6-bit cap) or c=7 with rho=0.45
    # Block-512 with FP16 metadata
    # Dissolved core (0) + Super Weight preservation
    chosen = top_candidates[0]["config"]
    freeze_final_config(chosen)
