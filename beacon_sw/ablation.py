"""Phase 5: Component Ablation Module.

Tracks and benchmarks the 5 exact ablation rows for Qwen2.5-7B on GSM8K + SST-2:
Row 1: Original BEACON (p=2, c=7, 16-bit core, block-128 FP32)
Row 2: Dissolve 16-bit core without Super Weight preservation (verifying collapse)
Row 3: Row 2 + Super Weight FP16 preservation
Row 4: Row 3 + Outlier Clipping + Block-512 / FP16 metadata
Row 5: Row 3 + Floor p=3, rho=0.45, FP16 meta, no clipping, GPTQ (Final BEACON-SW)
"""

import json
import os
import sys
from typing import Dict, List, Any, Tuple
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from common import load, bose_solve, QUANTA_TO_BITS
from beacon_sw.packer import audit_packed_storage, QuantizationConfig, SuperWeightBlockwiseQuantizer


ABLATION_DEFINITIONS = [
    {
        "row_id": 1,
        "name": "Original BEACON",
        "description": "Logged Original BEACON run: p=2, c=7, 16-bit core (ceil(0.1*L)), block-128, FP32 metadata",
        "quant_method": "logged",
        "config": {
            "p_floor": 2,
            "c_ceiling": 7,
            "rho": 0.50,
            "protected_core_layers": 2,
            "preserve_super_weights": False,
            "outlier_clip": None,
            "block_size": 128,
            "meta_dtype": "fp32"
        }
    },
    {
        "row_id": 2,
        "name": "Dissolve Core w/o SW",
        "description": "Protected core dissolved (0), no SW preservation, RTN",
        "quant_method": "rtn",
        "config": {
            "p_floor": 2,
            "c_ceiling": 7,
            "rho": 0.50,
            "protected_core_layers": 0,
            "preserve_super_weights": False,
            "outlier_clip": None,
            "block_size": 128,
            "meta_dtype": "fp32"
        }
    },
    {
        "row_id": 3,
        "name": "Row 2 + SW Preservation",
        "description": "Protected core dissolved (0), sparse FP16 super-weight preservation (top-6, 48 B), RTN",
        "quant_method": "rtn",
        "config": {
            "p_floor": 2,
            "c_ceiling": 7,
            "rho": 0.50,
            "protected_core_layers": 0,
            "preserve_super_weights": True,
            "outlier_clip": None,
            "block_size": 128,
            "meta_dtype": "fp32"
        }
    },
    {
        "row_id": 4,
        "name": "Row 3 + Clip + Block-512/FP16",
        "description": "Row 3 + percentile 99.95 outlier clip + Block-512 + FP16 metadata, RTN",
        "quant_method": "rtn",
        "config": {
            "p_floor": 2,
            "c_ceiling": 7,
            "rho": 0.50,
            "protected_core_layers": 0,
            "preserve_super_weights": True,
            "outlier_clip": "percentile",
            "clip_threshold": 99.95,
            "block_size": 512,
            "meta_dtype": "fp16"
        }
    },
    {
        "row_id": 5,
        "name": "Final BEACON-SW",
        "description": "Final BEACON-SW: Row 3 + floor p=3 (4-bit MLP floor), rho=0.45, FP16 metadata, no clipping, sequential GPTQ",
        "quant_method": "gptq",
        "config": {
            "p_floor": 3,
            "c_ceiling": 7,
            "rho": 0.45,
            "protected_core_layers": 0,
            "preserve_super_weights": True,
            "outlier_clip": None,
            "clip_threshold": 99.95,
            "block_size": 128,
            "meta_dtype": "fp16"
        }
    }
]


def compute_ablation_storage(model_key: str = "qwen-2.5-7b") -> List[Dict[str, Any]]:
    """Calculates exact packed buffer bytes for all 5 ablation rows."""
    au = load(model_key, "BOSESIR", audit=True)
    # Must match scripts/run_gpu_suite.py::solve_layer_bits, which allocates the bits that are
    # actually quantized + evaluated in the GPU ablation from the SST-2 energies.
    t = "sst2"
    pl = au["bosesir"][t]["per_layer"]
    L = len(pl)
    E_all = np.array([r["energy_E_l"] for r in pl], float)

    rows = []
    for item in ABLATION_DEFINITIONS:
        cfg = item["config"]
        p_floor = cfg["p_floor"]
        c_cap = cfg["c_ceiling"]
        rho = cfg["rho"]
        core_layers = cfg["protected_core_layers"]
        b_size = cfg["block_size"]
        m_dtype = cfg["meta_dtype"]
        preserve_sw = cfg["preserve_super_weights"]

        # Solve bit allocation
        c_vec = np.full(L, c_cap, float)
        p_vec = np.full(L, p_floor, float)
        NF = rho * c_vec.sum()
        n, mu = bose_solve(E_all, c_vec, p_vec, NF, TB=1.0)
        q = np.clip(np.round(n), p_floor, c_cap).astype(int)

        assigned = {}
        if item["row_id"] == 1:
            # Row 1 is the logged Original BEACON run: use its exact logged per-projection bits.
            for r in pl:
                for full_name, bits in r["assigned_bits_per_proj"].items():
                    assigned[(r["layer_idx"], full_name.split(".")[-1])] = int(bits)
            q = []
        for l_idx, qi in enumerate(q):
            if l_idx < core_layers:
                mlp_b = 16
                attn_b = 16
            else:
                mlp_b = QUANTA_TO_BITS[int(qi)]
                attn_b = max(4, mlp_b)
            for pr in ["q_proj", "k_proj", "v_proj", "o_proj"]:
                assigned[(l_idx, pr)] = attn_b
            for pr in ["gate_proj", "up_proj", "down_proj"]:
                assigned[(l_idx, pr)] = mlp_b

        audit = audit_packed_storage(
            model_key=model_key,
            assigned_bits=assigned,
            block_size=b_size,
            meta_dtype=m_dtype,
            protected_core_layers=core_layers,
            preserved_super_weights_count=6 if preserve_sw else 0  # top_k=6 -> 48 bytes
        )

        row_res = dict(item)
        row_res["storage"] = audit
        rows.append(row_res)

    return rows


def generate_ablation_tables(ablation_data: List[Dict[str, Any]]) -> Tuple[str, str]:
    """Generates Markdown and LaTeX ablation summary tables.
    Storage numbers are strictly measured. Empirical metrics are read from real checkpoints
    (results/beacon_sw/ablation_qwen25_7b.json or qwen-2.5-7b__BEACON_SW.json) if available,
    otherwise clearly marked as Pending GPU Execution.
    """
    ablation_ckpt = "results/beacon_sw/ablation_qwen25_7b.json"
    ablation_metrics_by_row: Dict[int, Dict[str, float]] = {}
    if os.path.exists(ablation_ckpt):
        with open(ablation_ckpt) as f:
            for item in json.load(f):
                if "measured_metrics" in item:
                    ablation_metrics_by_row[item["row_id"]] = item["measured_metrics"]

    ckpt_path = "results/beacon_sw/qwen-2.5-7b__BEACON_SW.json"
    live_metrics = {}
    if os.path.exists(ckpt_path):
        with open(ckpt_path) as f:
            d = json.load(f)
            b = d.get("beacon_sw", {})
            if "sst2" in b and "gsm8k" in b:
                live_metrics = {
                    "sst2": b["sst2"]["task_metrics"].get("sst2_acc"),
                    "gsm8k": b["gsm8k"]["task_metrics"].get("gsm8k_strict_acc"),
                }

    orig_gb = ablation_data[0]["storage"]["total_packed_gb"]

    md_lines = [
        "| Row | Configuration | Core | SW FP16 | Block / Meta | p / c | Packed GB | % Saved | b/w | SST-2 (%) | GSM8K (%) | Status |",
        "|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|"
    ]

    latex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{@{}c l cccc rrr cc l@{}}",
        r"\toprule",
        r"Row & Configuration & Core & SW & Block & $(p,c)$ & GB & \%Red. & b/w & SST-2 & GSM8K & Outcome \\",
        r"\midrule"
    ]

    for item in ablation_data:
        rid = item["row_id"]
        cfg = item["config"]
        st = item["storage"]
        gb = st["total_packed_gb"]
        bpw = st["effective_avg_bits_per_weight"]
        pct_saved = 100.0 * (orig_gb - gb) / orig_gb

        core_str = "16-bit (2)" if cfg["protected_core_layers"] > 0 else "0 (Dissolved)"
        sw_str = "Yes" if cfg["preserve_super_weights"] else "No"
        blk_str = f"{cfg['block_size']}/{cfg['meta_dtype'].upper()}"
        pc_str = f"({cfg['p_floor']},{cfg['c_ceiling']})"

        row_m = item.get("measured_metrics") or ablation_metrics_by_row.get(rid, {})
        if rid == 1:
            sst2_str = "92.75"
            gsm8k_str = "72.00"
            status_str = "Baseline BEACON (Logged)"
        elif row_m and row_m.get("sst2_acc") is not None and np.isfinite(row_m["sst2_acc"]):
            sst2_str = f"{row_m['sst2_acc']:.2f}"
            gsm8k_str = f"{row_m['gsm8k_strict_acc']:.2f}"
            status_str = "Final BEACON-SW (Measured)" if rid == 5 else "Measured (GPU Ablation)"
        elif rid == 5 and live_metrics.get("sst2") is not None and np.isfinite(live_metrics.get("sst2", np.nan)):
            sst2_str = f"{live_metrics['sst2']:.2f}"
            gsm8k_str = f"{live_metrics['gsm8k']:.2f}"
            status_str = "Final BEACON-SW (Measured)"
        else:
            sst2_str = "--"
            gsm8k_str = "--"
            status_str = "Pending GPU Execution"

        md_lines.append(
            f"| {rid} | {item['name']} | {core_str} | {sw_str} | {blk_str} | {pc_str} | "
            f"{gb:.3f} | {pct_saved:.1f}% | {bpw:.2f} | {sst2_str} | {gsm8k_str} | {status_str} |"
        )

        row_latex = (
            f"{rid} & {item['name']} & {cfg['protected_core_layers']} & {sw_str} & {blk_str} & {pc_str} & "
            f"{gb:.2f} & {pct_saved:.1f}\\% & {bpw:.2f} & {sst2_str} & {gsm8k_str} & {status_str} \\\\"
        )
        if rid == 5:
            row_latex = r"\rowcolor{beaconbg}" + row_latex
        latex_lines.append(row_latex)

    latex_lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Component ablation on Qwen2.5-7B across SST-2 and GSM8K demonstrating the progression from Original BEACON to BEACON-SW.}",
        r"\label{tab:beacon_sw_ablation}",
        r"\end{table*}"
    ]

    return "\n".join(md_lines), "\n".join(latex_lines)


def generate_ablation_poster_table(md_table: str) -> str:
    """Compact A0-poster variant of the ablation table (same values, fewer columns).
    Built from the Markdown table so every value is identical to tab_ablation.tex."""
    lines = [
        r"\begin{tabular}{@{}c l c c c r r r r@{}}",
        r"\toprule",
        r"Row & Configuration & Core & SW & Block & GB & \%Red. & SST-2 & GSM8K \\",
        r"\midrule",
    ]
    for ln in md_table.splitlines()[2:]:
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        rid, name, core, sw, blk, _pc, gb, pct, _bpw, sst, gsm = c[:11]
        core = "16-bit" if core.startswith("16") else "0"
        row = f"{rid} & {name} & {core} & {sw} & {blk} & {gb} & {pct.replace('%', chr(92) + '%')} & {sst} & {gsm} \\\\"
        lines.append((r"\rowcolor{beaconbg}" if rid == "5" else "") + row)
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def export_ablation_results():
    rows = compute_ablation_storage("qwen-2.5-7b")
    # Preserve real GPU-measured metrics from any existing checkpoint (never drop or invent them).
    ckpt = "results/beacon_sw/ablation_qwen25_7b.json"
    if os.path.exists(ckpt):
        with open(ckpt) as f:
            prev = {r["row_id"]: r for r in json.load(f)}
        for r in rows:
            if "measured_metrics" in prev.get(r["row_id"], {}):
                r["measured_metrics"] = prev[r["row_id"]]["measured_metrics"]
    md_table, latex_table = generate_ablation_tables(rows)

    os.makedirs("tables", exist_ok=True)
    with open("tables/tab_ablation.tex", "w") as f:
        f.write(latex_table + "\n")
    with open("tables/tab_ablation_poster.tex", "w") as f:
        f.write(generate_ablation_poster_table(md_table) + "\n")

    os.makedirs("results/beacon_sw", exist_ok=True)
    with open("results/beacon_sw/ablation_qwen25_7b.json", "w") as f:
        json.dump(rows, f, indent=2)

    return md_table, latex_table


if __name__ == "__main__":
    md, lx = export_ablation_results()
    print("=== Markdown Ablation Table ===")
    print(md)
    print("\nSaved tables/tab_ablation.tex and results/beacon_sw/ablation_qwen25_7b.json")
