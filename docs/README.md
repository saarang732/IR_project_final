# BEACON-SW Team Documentation & AI Agent Handoff Index

Welcome to the shared workspace for our **BEACON-SW (Super-Weight)** research poster project (*Improving LLM Compression While Retaining High Accuracy*).

Each member's brief below is written so **both you and your AI coding agent** (Antigravity, Claude Code, Cursor, Codex, etc.) can get up to speed immediately without breaking existing baselines or repeating debugging already completed.

---

## Quick Start for Any AI Agent

When opening this repo with your AI assistant, start with:

> *"Read `docs/PROJECT_CONTEXT.md`, `docs/POSTER_PLAN.md`, and `docs/<YOUR_NAME>.md`. Verify all file paths before editing, strictly follow the PTQ and no-fabrication rules, and help me complete my assigned Day 1–4 tasks."*

---

## Documentation Map

| File | Purpose | Audience |
|:---|:---|:---|
| [`PROJECT_CONTEXT.md`](./PROJECT_CONTEXT.md) | Codebase architecture, verified config, hard-won GPU bug fixes, strict PTQ & data rules, Git conflict-free workflow | **All 4 Agents & Humans (Read First)** |
| [`POSTER_PLAN.md`](./POSTER_PLAN.md) | 3-column academic poster layout, visual assets, 4-day timeline, 3-min relay pitch, Adaptive Weight Decay framing, Q&A prep | **Full Team** |
| [`ROHAN.md`](./ROHAN.md) | Track 1: `Qwen2.5-7B-Instruct` full 4-task GPU benchmark, repo merge + plot regeneration, Poster Left Column | **Rohan** |
| [`HITANSH.md`](./HITANSH.md) | Track 2: `Llama-3.1-8B-Instruct` gated HF setup & Kaggle `T4 x2` / 24GB GPU run, Poster Packer Diagram & Storage Chart | **Hitansh** |
| [`RISHABH.md`](./RISHABH.md) | Track 3: `Mistral-7B` Super-Weight collapse sanity check (`[1, 2070, 7310]`) + 4-task GPU run, Poster Method & Collapse Box | **Rishabh** |
| [`SWARAJ.md`](./SWARAJ.md) | Track 4: 5-Row Component Ablation GPU execution (`Rows 2–4`), doc sync (`TRACKER.md`, `RESULTS_SUMMARY.md`), Poster Layout & Print Lead | **Swaraj** |

---

## Ground-Truth Status Check (As of Commit `76f9089`)

* **Verified Complete (Local CPU):**
  * BEACON exact solver reproduction (`scripts/common.py::bose_solve`, `< 1e-12` error).
  * Super-weight detector (`beacon_sw/super_weight.py`) and blockwise quantizer/packer (`beacon_sw/packer.py`).
  * Frozen optimal config (`configs/beacon_sw/final.json`): `p_floor=3, c_ceiling=7, rho=0.45, block_size=128, meta_dtype="fp16", protected_core_layers=0, preserve_super_weights=true, outlier_clip=null`.
  * Exact packed buffer storage reductions verified (`-17.42%` Qwen `5.764 GB`, `-25.84%` Mistral `4.375 GB`, `-20.58%` Llama `5.946 GB`).
  * Unit tests: **8/8 passing** (`PYTHONPATH=. pytest tests/`).
* **Remaining (4-Day Team Sprint):**
  * Live GPU task benchmarks on 7B–8B weights (`Qwen2.5-7B`, `Mistral-7B`, `Llama-3.1-8B` + `Ablation Rows 2–4`) to populate real empirical accuracy into `results/beacon_sw/` and regenerate `fig_pareto_sw.pdf` & `tab_main.tex`.
  * Poster assembly, review, printing, and rehearsal.
