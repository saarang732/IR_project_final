#!/usr/bin/env python3
"""Phase 6: Plotting and Presentation Asset Generation for BEACON-SW.

Generates:
1. Quality vs. Storage Pareto Frontier (fig_pareto_sw.pdf & .png)
2. Storage Breakdown Stacked Bar Chart (fig_storage_breakdown.pdf & .png)
3. Regenerates tab_main.tex including BEACON-SW rows.
"""

import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from common import (
    TAB, MODELS, NICE_MODEL, SHORT_MODEL, TASKS, TASKS4, CONDS, PRIMARY,
    COND_LABEL_MPL, storage_pct, load, ret, ret_mean, gb_mean, C, savefig,
    bose_solve, QUANTA_TO_BITS
)
from beacon_sw.packer import audit_packed_storage

# Additional plot styling
MARK = {"M0": "o", "M1": "s", "M2": "^", "M3": "D", "BEACON": "X", "BEACON_SW": "*"}
COLOR_MAP = {
    "M0": "#3d3d3d",       # FP16 (charcoal)
    "M1": "#9cb8d1",       # INT8 (soft blue)
    "M2": "#3f6fa6",       # INT4 (navy)
    "M3": "#e07b39",       # Fermi-Dirac (orange)
    "BEACON": "#a3195b",   # BEACON (magenta/crimson)
    "BEACON_SW": "#0d9488" # BEACON-SW (teal)
}


def get_sw_retention(model: str, task: str) -> float:
    """Computes BEACON-SW retention (%) against matched-harness FP16 when recorded, else M0."""
    sw_val = TAB[model].get(("BEACON_SW", task), (np.nan,))[0]
    if not np.isfinite(sw_val):
        return float("nan")
    ckpt = load(model, "BEACON_SW")
    if ckpt and isinstance(ckpt.get("fp16_matched"), dict):
        fp16_val = ckpt["fp16_matched"].get(task)
        if fp16_val is not None and np.isfinite(fp16_val) and fp16_val > 0:
            return 100.0 * float(sw_val) / float(fp16_val)
    return ret(model, "BEACON_SW", task)


def plot_pareto_frontier():
    """Generates the multi-model Quality vs Storage Pareto Frontier."""
    models_to_plot = ["qwen-2.5-7b", "mistral-7b", "llama-3_1-8b"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3), gridspec_kw={"wspace": 0.28})

    max_mean_y = 105.0
    panel_data = []
    for m in models_to_plot:
        entries = []
        for cond in ["M0", "M1", "M2", "M3", "BEACON", "BEACON_SW"]:
            vals = [
                (get_sw_retention(m, t) if cond == "BEACON_SW" else ret(m, cond, t))
                for t in TASKS4
                if (cond, t) in TAB[m]
            ]
            vals = [v for v in vals if np.isfinite(v)]
            if not vals:
                continue
            y = float(np.mean(vals))
            max_mean_y = max(max_mean_y, y)
            entries.append((cond, storage_pct(m, cond), y, min(vals), max(vals)))
        panel_data.append((m, entries))

    y_upper = max(115.0, float(np.ceil((max_mean_y + 8.0) / 10.0) * 10.0))

    for ax, (m, entries) in zip(axes, panel_data):
        for cond, x, y, y_err_min, y_err_max in entries:
            col = COLOR_MAP[cond]
            mrk = MARK[cond]
            sz = 105 if cond == "BEACON_SW" else (65 if cond == "BEACON" else 35)
            z_ord = 6 if cond == "BEACON_SW" else 4

            # Error bar for task range
            ax.plot([x, x], [y_err_min, y_err_max], color=col, lw=1.0, alpha=0.45, zorder=2)
            ax.scatter(
                [x], [y], s=sz, marker=mrk, color=col, edgecolor="white", lw=0.6, zorder=z_ord,
                label=COND_LABEL_MPL[cond] if m == models_to_plot[0] else ""
            )

        ax.axhline(100, color="#888888", lw=0.6, ls=":")
        ax.set_title(NICE_MODEL[m], loc="left", fontsize=8.2, fontweight="bold", pad=3)
        ax.set_xlim(22, 60)
        ax.set_ylim(40, y_upper)
        ax.set_xlabel("Storage (% of FP16)", labelpad=2, fontsize=7.5)
        if m == models_to_plot[0]:
            ax.set_ylabel("Quality Retained w/o ICD (%)", labelpad=2, fontsize=7.5)
        else:
            ax.tick_params(labelleft=False)

        # Highlight target storage region
        ax.axvspan(22, 40, color="#0d9488", alpha=0.06, lw=0)

    handles = [
        plt.Line2D([], [], color=COLOR_MAP[c], marker=MARK[c], ls="", ms=7 if "BEACON" in c else 5,
                   label=COND_LABEL_MPL[c])
        for c in ["M0", "M1", "M2", "M3", "BEACON", "BEACON_SW"]
    ]
    handles.append(plt.Line2D([], [], color="#888888", lw=1.0, alpha=0.6, label="Per-task range"))

    fig.legend(handles=handles, ncol=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.12),
               fontsize=6.8, handletextpad=0.2, columnspacing=0.9)

    fig.savefig("figures/fig_pareto_sw.pdf", bbox_inches="tight")
    fig.savefig("figures/fig_pareto_sw.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved figures/fig_pareto_sw.pdf and .png")


def plot_storage_breakdown():
    """Generates the stacked bar chart comparing Original BEACON vs BEACON-SW from audited forensics."""
    models = ["qwen-2.5-7b", "mistral-7b", "llama-3_1-8b"]
    labels = ["Qwen2.5-7B", "Mistral-7B", "Llama-3.1-8B"]

    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    x_indices = np.arange(len(models))
    width = 0.32

    cat_colors = {
        "core": "#d0453a",      # Protected 16-bit core (red)
        "meta": "#e07b39",      # Metadata scales/zero-points (orange)
        "payload": "#3f6fa6",   # Quantized weight bits (blue)
        "embed": "#6b3fa0",     # Native embeddings & norms (purple)
    }

    with open("results/beacon_sw/layer_bit_forensics.json") as f:
        forensics = json.load(f)

    for idx, m in enumerate(models):
        m_data = forensics[m]
        orig_tasks = list(m_data["original_beacon_by_task"].values())
        orig_st = {
            k: float(np.mean([t["storage"][k] for t in orig_tasks]))
            for k in ("embeddings_and_norms_bytes", "weight_payload_bytes", "metadata_bytes", "core_fp16_bytes", "bias_bytes", "total_packed_gb")
        }
        sw_st = m_data["beacon_sw"]["storage"]

        # Plot Original Bar (4-task average from layer_bit_forensics.json)
        x_orig = x_indices[idx] - width / 2 - 0.02
        b0 = 0.0
        p_embed = orig_st["embeddings_and_norms_bytes"] / 1e9
        p_pay = (orig_st["weight_payload_bytes"] + orig_st["bias_bytes"]) / 1e9
        p_meta = orig_st["metadata_bytes"] / 1e9
        p_core = orig_st["core_fp16_bytes"] / 1e9

        ax.bar(x_orig, p_embed, width, bottom=b0, color=cat_colors["embed"], edgecolor="white", lw=0.4)
        b0 += p_embed
        ax.bar(x_orig, p_pay, width, bottom=b0, color=cat_colors["payload"], edgecolor="white", lw=0.4)
        b0 += p_pay
        ax.bar(x_orig, p_meta, width, bottom=b0, color=cat_colors["meta"], edgecolor="white", lw=0.4)
        b0 += p_meta
        ax.bar(x_orig, p_core, width, bottom=b0, color=cat_colors["core"], edgecolor="white", lw=0.4)
        orig_gb = orig_st["total_packed_gb"]

        ax.text(x_orig, orig_gb + 0.12, f"{orig_gb:.2f}G", ha="center", va="bottom", fontsize=6.8, fontweight="bold")

        # Plot BEACON-SW Bar (audited storage from layer_bit_forensics.json)
        x_sw = x_indices[idx] + width / 2 + 0.02
        b1 = 0.0
        sw_embed = sw_st["embeddings_and_norms_bytes"] / 1e9
        sw_pay = (sw_st["weight_payload_bytes"] + sw_st["bias_bytes"]) / 1e9
        sw_meta = sw_st["metadata_bytes"] / 1e9
        sw_core = sw_st["core_fp16_bytes"] / 1e9

        ax.bar(x_sw, sw_embed, width, bottom=b1, color=cat_colors["embed"], edgecolor="white", lw=0.4)
        b1 += sw_embed
        ax.bar(x_sw, sw_pay, width, bottom=b1, color=cat_colors["payload"], edgecolor="white", lw=0.4)
        b1 += sw_pay
        ax.bar(x_sw, sw_meta, width, bottom=b1, color=cat_colors["meta"], edgecolor="white", lw=0.4)
        b1 += sw_meta
        ax.bar(x_sw, sw_core, width, bottom=b1, color=cat_colors["core"], edgecolor="white", lw=0.4)
        sw_gb = sw_st["total_packed_gb"]

        pct_reduction = 100.0 * (orig_gb - sw_gb) / orig_gb
        ax.text(x_sw, sw_gb + 0.12, f"{sw_gb:.2f}G\n(-{pct_reduction:.1f}%)", ha="center", va="bottom",
                fontsize=6.8, fontweight="bold", color="#0d9488")

    ax.set_xticks(x_indices)
    ax.set_xticklabels(labels, fontsize=8.2, fontweight="bold")
    ax.set_ylabel("Packed Storage Buffer (GB)", fontsize=8)
    ax.set_ylim(0, 8.8)

    legend_patches = [
        Patch(facecolor=cat_colors["core"], label="Protected Core (16-bit)"),
        Patch(facecolor=cat_colors["meta"], label="Block Metadata (Scale/Zero)"),
        Patch(facecolor=cat_colors["payload"], label="Quantized Weight Payload"),
        Patch(facecolor=cat_colors["embed"], label="Native Embeddings / Norms")
    ]
    fig.legend(handles=legend_patches, loc="upper center", bbox_to_anchor=(0.5, 0.97),
               frameon=False, fontsize=6.6, ncol=4, handletextpad=0.3, columnspacing=0.9)
    ax.set_title("Storage Buffer Breakdown: Original BEACON (Left) vs. BEACON-SW (Right)",
                 fontsize=8.5, pad=26, loc="left", fontweight="bold")

    fig.savefig("figures/fig_storage_breakdown.pdf", bbox_inches="tight")
    fig.savefig("figures/fig_storage_breakdown.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved figures/fig_storage_breakdown.pdf and .png")


def fmt(x, d=1):
    return "--" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def update_main_table():
    """Generates updated tables/tab_main.tex with BEACON-SW included."""
    from common import TABS
    L = [
        r"\begin{tabular}{@{}l rrr rrrrr rr@{}}",
        r"\toprule",
        r"& \multicolumn{3}{c}{\textit{storage}} & \multicolumn{5}{c}{\textit{task metric}} & \multicolumn{2}{c}{\textit{retained (\%)}} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-9}\cmidrule(l){10-11}",
        r"Condition & GB & \%FP16 & b/w & SST-2 & SQuAD & GSM8K & CNN/DM & ICD-10 & all 5 & w/o ICD \\",
        r"\midrule"
    ]

    for k, m in enumerate(["qwen-2.5-7b", "mistral-7b", "llama-3_1-8b"]):
        if k:
            L.append(r"\midrule")
        L.append(r"\multicolumn{11}{@{}l}{\textbf{%s}} \\" % NICE_MODEL[m])
        for cond in ["M0", "M1", "M2", "M3", "BEACON", "BEACON_SW"]:
            v_check = TAB[m].get((cond, "gsm8k"))
            if v_check is None or np.isnan(v_check[0]):
                continue

            lab = {
                "M0": "FP16", "M1": "INT8", "M2": "INT4", "M3": "Fermi--Dirac",
                "BEACON": "BEACON", "BEACON_SW": r"\textbf{BEACON-SW}"
            }[cond]

            vals = [TAB[m][(cond, t)][0] for t in TASKS]
            gb_vals = [TAB[m][(cond, t)][1] for t in TASKS if np.isfinite(TAB[m][(cond, t)][1])]
            gb = float(np.mean(gb_vals)) if gb_vals else float("nan")
            pct = (100.0 * gb / TAB[m][("M0", "sst2")][3]) if np.isfinite(gb) else float("nan")
            bpw_vals = [TAB[m][(cond, t)][2] for t in TASKS if np.isfinite(TAB[m][(cond, t)][2])]
            bpw = float(np.mean(bpw_vals)) if bpw_vals else float("nan")
            cells = " & ".join(fmt(v, 1 if (np.isfinite(v) and v >= 10) else 2) for v in vals)
            if cond == "BEACON_SW":
                ckpt = load(m, "BEACON_SW")
                fp_m = ckpt.get("fp16_matched", {}) if ckpt else {}
                if fp_m:
                    fp_gb = TAB[m][("M0", "sst2")][3]
                    fp_vals = [fp_m.get(t, float("nan")) for t in TASKS]
                    fp_cells = " & ".join(fmt(v, 1 if (np.isfinite(v) and v >= 10) else 2) for v in fp_vals)
                    L.append(
                        f"\\textit{{FP16 (matched)}} & {fmt(fp_gb)} & 100 & 16.00 & {fp_cells} & 100.0 & 100.0 \\\\"
                    )
                r_all = [get_sw_retention(m, t) for t in TASKS]
                r_4 = [get_sw_retention(m, t) for t in TASKS4]
                ret_all = float(np.nanmean(r_all)) if any(np.isfinite(x) for x in r_all) else float("nan")
                ret_no_icd = float(np.nanmean(r_4)) if any(np.isfinite(x) for x in r_4) else float("nan")
            else:
                ret_all = ret_mean(m, cond)
                ret_no_icd = ret_mean(m, cond, TASKS4)
            row = (f"{lab} & {fmt(gb)} & {fmt(pct, 0)} & {fmt(bpw, 2)} & {cells} & "
                   f"{fmt(ret_all)} & {fmt(ret_no_icd)} \\\\")
            if cond == "BEACON_SW":
                row = r"\rowcolor{beaconbg}" + row
            L.append(row)

    L += [
        r"\bottomrule",
        r"\multicolumn{11}{@{}l}{\footnotesize \textit{Note:} FP16--BEACON rows use the earlier logged harness; FP16 (matched) and BEACON-SW use identical 4-shot/2-shot prompts.} \\",
        r"\end{tabular}",
    ]
    with open(os.path.join(TABS, "tab_main.tex"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("Updated tables/tab_main.tex")


if __name__ == "__main__":
    plot_pareto_frontier()
    plot_storage_breakdown()
    update_main_table()
