"""Packer diagram + byte-accounting check for poster block 5 (Hitansh).

Run from the repo root:  PYTHONPATH=. python docs/hitansh/make_fig_packer.py

Every byte figure comes from beacon_sw.packer.audit_packed_storage, using the same
allocation logic as beacon_sw/plot_results.py::plot_storage_breakdown. The script
asserts every number quoted in docs/hitansh/POSTER_BOX.md before drawing, so a
stale number fails loudly instead of reaching the poster.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

import beacon_sw.plot_results as pr
from beacon_sw.packer import audit_packed_storage

MODELS = ["qwen-2.5-7b", "mistral-7b", "llama-3_1-8b"]
TASKS4 = ["sst2", "gsm8k", "squad_v2", "summarization"]
GB = 1e9


def _orig_audit(model: str, task: str) -> dict[str, Any]:
    """Original BEACON packed bytes for one task's logged allocation (FP32 meta, FP16 core)."""
    au = json.loads(Path(f"data/{model}__BOSESIR__audit.json").read_text())["bosesir"][
        task
    ]
    assigned = {
        (l["layer_idx"], p.split(".")[-1]): b
        for l in au["per_layer"]
        for p, b in l["assigned_bits_per_proj"].items()
    }
    return audit_packed_storage(model, assigned, 128, "fp32", len(au["core_layers"]), 0)


def _sw_audit(model: str, cfg: dict[str, Any], n_sw: int) -> dict[str, Any]:
    """BEACON-SW packed bytes, solving the allocation exactly as plot_results.py does."""
    pl = json.loads(Path(f"data/{model}__BOSESIR__audit.json").read_text())["bosesir"][
        "gsm8k"
    ]["per_layer"]
    energy = np.array([r["energy_E_l"] for r in pl], float)
    c = np.full(len(pl), cfg["c_ceiling"], float)
    p = np.full(len(pl), cfg["p_floor"], float)
    n, _ = pr.bose_solve(energy, c, p, cfg["rho"] * c.sum(), TB=1.0)
    q = np.clip(np.round(n), cfg["p_floor"], cfg["c_ceiling"]).astype(int)
    assigned: dict[tuple[int, str], int] = {}
    for li, qi in enumerate(q):
        mlp_bits = pr.QUANTA_TO_BITS[int(qi)]
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            assigned[(li, proj)] = max(4, mlp_bits)  # attention never below 4 bits
        for proj in ("gate_proj", "up_proj", "down_proj"):
            assigned[(li, proj)] = mlp_bits
    return audit_packed_storage(
        model,
        assigned,
        cfg["block_size"],
        cfg["meta_dtype"],
        cfg["protected_core_layers"],
        n_sw,
    )


def check_box_numbers() -> dict[str, dict[str, Any]]:
    """Recompute and assert every number quoted in POSTER_BOX.md."""
    cfg = json.loads(Path("configs/beacon_sw/final.json").read_text())
    expect = {  # model: (orig avg GB, measured GB, saved %, core GB, meta GB)
        "qwen-2.5-7b": (6.980, 5.764, 17.42, 0.932, 0.175),
        "mistral-7b": (5.899, 4.354, 26.18, 1.309, 0.177),
        "llama-3_1-8b": (7.486, 5.946, 20.58, 1.309, 0.177),
    }
    sw_cfg = json.loads(Path("configs/beacon_sw/super_weights.json").read_text())
    # Benchmarked checkpoints are Instruct; plain "mistral-7b" holds the base-model reference.
    sw_key = {"qwen-2.5-7b": "qwen-2.5-7b", "mistral-7b": "mistral-7b-instruct"}
    exp_core_layers = {
        "qwen-2.5-7b": [0, 1],
        "mistral-7b": [0, 1, 2],
        "llama-3_1-8b": [0, 1, 2],
    }
    # Figure says "b = 4-8 bits": the bit range reachable between the solver's floor and ceiling.
    reachable = [
        pr.QUANTA_TO_BITS[q] for q in range(cfg["p_floor"], cfg["c_ceiling"] + 1)
    ]
    assert (min(reachable), max(reachable)) == (4, 8), reachable
    out: dict[str, dict[str, Any]] = {}
    for m in MODELS:
        n_sw = len(sw_cfg[sw_key.get(m, m)])
        assert n_sw == 6, (m, n_sw)  # "six super weights", 6 x 8 B = 48 B
        au = json.loads(Path(f"data/{m}__BOSESIR__audit.json").read_text())["bosesir"]
        assert all(au[t]["core_layers"] == exp_core_layers[m] for t in TASKS4), m
        origs = [_orig_audit(m, t) for t in TASKS4]
        sw = _sw_audit(m, cfg, n_sw)
        measured = json.loads(Path(f"data/{m}__BEACON_SW.json").read_text())
        meas_gb = {
            measured["beacon_sw"][t]["weights_gb"] for t in TASKS4
        }  # ignore stale icd10 entries
        assert len(meas_gb) == 1, (m, meas_gb)  # one packed size across all 4 tasks
        meas = meas_gb.pop()
        orig_avg = float(np.mean([o["total_packed_bytes"] for o in origs])) / GB
        # Core and metadata bytes do not depend on the task's allocation; check that.
        cores = {o["core_fp16_bytes"] for o in origs}
        metas = {o["metadata_bytes"] for o in origs}
        assert len(cores) == 1 and len(metas) == 1, (m, cores, metas)
        core = (cores.pop() - sw["core_fp16_bytes"]) / GB
        meta = (metas.pop() - sw["metadata_bytes"]) / GB
        rest = (
            orig_avg - meas - core - meta
        )  # net payload change (incl. former core layers now quantised)
        saved = 100 * (1 - meas / orig_avg)
        exp_bias = (
            258048 if m == "qwen-2.5-7b" else 0
        )  # FP16 biases, unchanged by BEACON-SW
        assert sw["bias_bytes"] == exp_bias and all(
            o["bias_bytes"] == exp_bias for o in origs
        )
        e = expect[m]
        got = (
            round(orig_avg, 3),
            round(meas, 3),
            round(saved, 2),
            round(core, 3),
            round(meta, 3),
        )
        assert got == e, (m, got, e)
        assert sw["super_weight_dict_bytes"] == 48 and sw["core_fp16_bytes"] == 0
        exp_rest = {"qwen-2.5-7b": 0.109, "mistral-7b": 0.059, "llama-3_1-8b": 0.055}[m]
        assert round(rest, 3) == exp_rest, (m, rest)
        out[m] = {"orig": origs[1], "sw": sw, "rest": rest}
        print(
            f"{m:13s} orig {orig_avg:.3f}  meas {meas:.3f}  -{saved:.2f}%  core -{core:.3f}"
            f"  meta -{meta:.4f}  payload -{rest:.3f}  SW dict {sw['super_weight_dict_bytes']} B"
        )
    # Llama: the chart-style recompute must reproduce the measured run exactly.
    lsw = out["llama-3_1-8b"]["sw"]
    assert round(lsw["total_packed_bytes"] / GB, 3) == 5.946
    assert (
        round(lsw["embeddings_and_norms_bytes"] / GB, 2) == 2.10
    )  # cited in the caption
    # Metadata saving is net: FP32 (8 B/block) on 29 non-core layers -> FP16 (4 B/block) on
    # all 32, so it is less than a pure halving of the original metadata.
    lo = out["llama-3_1-8b"]["orig"]
    assert (
        lsw["metadata_bytes"] * 2 > lo["metadata_bytes"]
    )  # new blocks from ex-core layers
    sw_ref = json.loads(Path("configs/beacon_sw/super_weights.json").read_text())[
        "llama-3_1-8b"
    ][0]
    assert (sw_ref["layer"], sw_ref["row"], sw_ref["col"]) == (1, 788, 2427)
    assert round(sw_ref["weight_value"], 3) == -0.605
    # Ablation rows cited in the text (Qwen, 50 samples/task) and Qwen's matched FP16.
    abl = {
        r["row_id"]: r
        for r in json.loads(
            Path("results/beacon_sw/ablation_qwen25_7b.json").read_text()
        )
    }
    for rid, (sst2, gsm8k) in {2: (96.0, 76.0), 3: (96.0, 72.0)}.items():
        mm = abl[rid]["measured_metrics"]
        assert (mm["sst2_acc"], mm["gsm8k_strict_acc"]) == (sst2, gsm8k), (rid, mm)
    # Row 2 vs Row 1 differs only in the core; Row 3 vs Row 2 only in SW preservation (+48 B).
    cfg_diff = lambda a, b: {
        k for k in abl[a]["config"] if abl[a]["config"][k] != abl[b]["config"][k]
    }
    assert cfg_diff(2, 1) == {"protected_core_layers"} and cfg_diff(3, 2) == {
        "preserve_super_weights"
    }
    assert (
        round(
            (
                abl[3]["storage"]["total_packed_gb"]
                - abl[2]["storage"]["total_packed_gb"]
            )
            * GB
        )
        == 48
    )
    assert round(abl[2]["storage"]["total_packed_gb"], 3) == 6.358
    qfp = json.loads(Path("data/qwen-2.5-7b__BEACON_SW.json").read_text())[
        "fp16_matched"
    ]
    assert (qfp["sst2"], qfp["gsm8k"]) == (100.0, 74.0), qfp
    return out


bd = check_box_numbers()["llama-3_1-8b"]

# Same palette as beacon_sw/plot_results.py::plot_storage_breakdown
C = {
    "core": "#d0453a",
    "meta": "#e07b39",
    "payload": "#3f6fa6",
    "embed": "#6b3fa0",
    "sw": "#0d9488",
}
INK, MUTED, PANEL = "#1f2933", "#5b6770", "#f4f6f7"

o, s = bd["orig"], bd["sw"]
GB = 1e9
core_saved = (o["core_fp16_bytes"] - s["core_fp16_bytes"]) / GB
meta_saved = (o["metadata_bytes"] - s["metadata_bytes"]) / GB
sw_bytes = s["super_weight_dict_bytes"]
assert sw_bytes == 48, sw_bytes  # 6 entries x 8 B
n_sw_llama = sw_bytes // 8

n_layers = len(
    json.loads(Path("data/llama-3_1-8b__BOSESIR__audit.json").read_text())["bosesir"][
        "gsm8k"
    ]["per_layer"]
)
assert n_layers == 32, (
    n_layers
)  # "all 32 layers" / core layers dissolve into the payload

# Poster scale: block 5's \linewidth is ~13.5 in, so this figure prints at ~1:1.
# Smallest text is 16 pt and titles 22 pt, against 25 pt body text.
FS_TITLE, FS_BODY, FS_CELL = 22, 17, 16
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FS_BODY})
fig, ax = plt.subplots(figsize=(13.7, 6.0))
ax.set_xlim(0, 137)
ax.set_ylim(0, 61)
ax.axis("off")


def panel(x: float, y: float, w: float, h: float, title: str) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.4,rounding_size=1.2",
            fc=PANEL,
            ec="#c9d1d6",
            lw=1.2,
        )
    )
    ax.text(
        x + 1, y + h - 1.2, title, fontsize=FS_TITLE, weight="bold", color=INK, va="top"
    )


def arrow(a: tuple[float, float], b: tuple[float, float], color: str = INK) -> None:
    ax.add_patch(
        FancyArrowPatch(
            a,
            b,
            arrowstyle="-|>",
            mutation_scale=26,
            lw=2.5,
            color=color,
            shrinkA=0,
            shrinkB=0,
        )
    )


def cell(
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str,
    label: str = "",
    tc: str = "white",
) -> None:
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec="white", lw=1.5))
    if label:
        ax.text(
            x + w / 2,
            y + h / 2,
            label,
            ha="center",
            va="center",
            fontsize=FS_CELL,
            color=tc,
            weight="bold",
            linespacing=1.0,
        )


def line(x: float, y: float, txt: str, color: str = INK, bold: bool = False) -> None:
    ax.text(
        x,
        y,
        txt,
        fontsize=FS_BODY,
        color=color,
        weight="bold" if bold else "normal",
        va="center",
    )


# ---- A: input projection (Llama layers.1.mlp.down_proj) ------------------------------
panel(1, 12, 27, 38, "Weight W")
gx, gy, cw = 3.3, 25.0, 2.8
for r in range(6):
    for c in range(8):
        cell(
            gx + c * cw, gy + r * cw, cw, cw, C["sw"] if (r, c) == (2, 5) else "#9fb4cc"
        )
for yy, txt in ((21.5, "super weight"), (18.3, "W[788, 2427]"), (15.1, "= −0.605")):
    ax.text(
        14.5,
        yy,
        txt,
        ha="center",
        va="center",
        fontsize=FS_BODY,
        color=C["sw"],
        weight="bold",
    )

# ---- B: sparse super-weight dictionary -----------------------------------------------
panel(34, 35, 61, 25, f"① Copy out {n_sw_llama} super weights")
fields = [("layer", "uint16"), ("row", "uint16"), ("col", "uint16"), ("value", "FP16")]
fx, fw = 36.2, 12.8
for i, (name, dt) in enumerate(fields):
    cell(fx + i * fw, 45.0, fw, 7.0, C["sw"], f"{name}\n{dt}")
    cell(fx + i * fw, 40.3, fw, 4.7, "white", ["1", "788", "2427", "−0.605"][i], tc=INK)
    ax.add_patch(Rectangle((fx + i * fw, 40.3), fw, 4.7, fc="none", ec=C["sw"], lw=1.2))
line(fx, 37.4, f"8 B/entry × {n_sw_llama} = {sw_bytes} B total", C["sw"], bold=True)

# ---- C: block-128 GPTQ packing -------------------------------------------------------
panel(34, 1, 61, 30, "② Quantise all layers")
by = 19.5
cell(36.2, by, 28, 5.5, C["payload"], "128 × b bits")
cell(64.2, by, 12, 5.5, C["meta"], "scale\nFP16")
cell(76.2, by, 12, 5.5, C["meta"], "min\nFP16")
line(36.2, 16.2, "GPTQ, b = 4–8 bits (solver)", MUTED)
line(36.2, 12.2, "scale + min: 4 B (was 8 B)", C["meta"], bold=True)
line(36.2, 8.7, f"net metadata −{meta_saved:.3f} GB", C["meta"])
line(36.2, 4.4, f"FP16 core {core_saved:.3f} GB → 0", C["core"], bold=True)

# ---- D: load / restore ---------------------------------------------------------------
panel(101, 12, 35, 38, "③ Load")
line(103, 42.5, "dequantise:")
line(103, 39.0, "w = q·scale + min")
line(103, 31.5, f"write the {n_sw_llama} exact", C["sw"], bold=True)
line(103, 28.0, "FP16 values back", C["sw"], bold=True)
line(103, 20.5, "W[788, 2427]")
line(103, 17.0, "= −0.605 (exact)")

# ---- arrows --------------------------------------------------------------------------
arrow((28.8, 40), (33.4, 45))
arrow((28.8, 22), (33.4, 17))
arrow((95.6, 45), (100.4, 36), C["sw"])
arrow((95.6, 17), (100.4, 24), C["payload"])

out = Path("docs/hitansh")
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "fig_packer.pdf", bbox_inches="tight")
fig.savefig(out / "fig_packer.png", dpi=300, bbox_inches="tight")
print("saved", out / "fig_packer.pdf")
