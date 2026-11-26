#!/usr/bin/env python3
"""Track 5 (Naitik): poster figures for the super-weight box and the 3-bit stat block.

Reads only measured outputs:
  results/beacon_sw/layer_bit_forensics.json  (scripts/export_sw_forensics.py)
  results/beacon_sw/sw_top6_detection.json    (live Kaggle T4 x2 run)
Writes only docs/naitik/fig_bit_shift.{png,pdf} and docs/naitik/fig_sw_collapse.{png,pdf}.
"""

import collections
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "docs", "naitik")

# Poster palette (docs/POSTER_PLAN.md); pair validated for CVD separation.
ORIG, SW = "#a3195b", "#0d9488"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#ffffff"

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})

MODELS = [("qwen-2.5-7b", "Qwen2.5-7B"), ("mistral-7b", "Mistral-7B"), ("llama-3_1-8b", "Llama-3.1-8B")]
BITS = [3, 4, 5, 6, 8, 16]
TASK = "gsm8k"


def _mlp_hist(per_layer):
    return collections.Counter(int(r["mlp_bits"]) for r in per_layer)


def fig_bit_shift(forensics):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    x = range(len(BITS))
    w = 0.38
    for ax, (key, label) in zip(axes, MODELS):
        m = forensics[key]
        o = _mlp_hist(m["original_beacon_by_task"][TASK]["per_layer"])
        s = _mlp_hist(m["beacon_sw"]["per_layer"])
        ax.bar([i - w / 2 - 0.01 for i in x], [o.get(b, 0) for b in BITS], w, color=ORIG, label="Original BEACON")
        ax.bar([i + w / 2 + 0.01 for i in x], [s.get(b, 0) for b in BITS], w, color=SW, label="BEACON-SW")
        ax.set_xticks(list(x), [f"{b}" for b in BITS])
        ax.set_xlabel("MLP bit-width")
        ax.set_title(f"{label}  ({m['n_layers']} layers)", color=INK, fontsize=12, loc="left")
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        n3 = o.get(3, 0)
        ax.text(2.0, 20, f"3-bit MLP layers\n{n3} → 0", fontsize=11, color=INK, ha="left", va="center")
    axes[0].set_ylabel("Number of layers")
    axes[0].set_ylim(0, max(axes[0].get_ylim()[1], 36))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, fontsize=11)
    fig.suptitle("Raising the solver floor (p = 2 → 3) removes every 3-bit MLP layer and the 16-bit core",
                 x=0.01, ha="left", color=INK, fontsize=13)
    fig.text(0.01, -0.02, f"Original BEACON: logged BOSESIR allocation ({TASK}). BEACON-SW: configs/beacon_sw/final.json. "
             "Source: results/beacon_sw/layer_bit_forensics.json", fontsize=8.5, color=MUTED, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def fig_sw_collapse(det):
    rows = [("mistral-7b-base", "Mistral-7B (base)"), ("mistral-7b-instruct", "Mistral-7B-Instruct"),
            ("qwen-2.5-7b", "Qwen2.5-7B-Instruct")]
    fig, ax = plt.subplots(figsize=(8, 3.0))
    ys = list(range(len(rows)))[::-1]
    for y, (key, label) in zip(ys, rows):
        r = det[key]
        top = r["top6"][0]
        ratio = top["ppl_zeroed_alone"] / r["ppl_baseline"]
        ax.barh(y, ratio, height=0.5, color=INK2, left=0)
        ax.text(ratio * 1.08, y, f"{ratio:,.2f}×   (PPL {r['ppl_baseline']:.2f} → {top['ppl_zeroed_alone']:,.2f})",
                va="center", fontsize=10.5, color=INK)
        ax.text(-0.02, y, f"{label}\nL{top['layer']} [{top['row']}, {top['col']}]", transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=10, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(1, 20000)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.axvline(1, color=MUTED, linewidth=0.8)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8, which="major")
    ax.set_axisbelow(True)
    ax.set_xlabel("Perplexity multiplier when ONLY the rank-1 super weight is zeroed (log scale)")
    ax.set_title("Zeroing one scalar: catastrophic in Mistral base, mild in Instruct models",
                 loc="left", color=INK, fontsize=12)
    fig.text(0.01, -0.04, "Live fp16 on Kaggle T4 x2; restoring the weight returns PPL exactly to baseline. "
             "Source: results/beacon_sw/sw_top6_detection.json", fontsize=8.5, color=MUTED, ha="left")
    fig.tight_layout()
    return fig


def main():
    with open(os.path.join(ROOT, "results", "beacon_sw", "layer_bit_forensics.json")) as f:
        forensics = json.load(f)
    with open(os.path.join(ROOT, "results", "beacon_sw", "sw_top6_detection.json")) as f:
        det = json.load(f)
    os.makedirs(OUT, exist_ok=True)
    for name, fig in (("fig_bit_shift", fig_bit_shift(forensics)), ("fig_sw_collapse", fig_sw_collapse(det))):
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved docs/naitik/{name}.png/.pdf")


if __name__ == "__main__":
    main()
