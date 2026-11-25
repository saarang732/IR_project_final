# BEACON-SW Team Documentation & AI Agent Handoff Index

Welcome to the shared workspace for our **BEACON-SW (Super-Weight)** research poster project (*Improving LLM Compression While Retaining High Accuracy*).

Each member's brief below is written so **both you and your AI coding agent** (Antigravity, Claude Code, Cursor, Codex, etc.) can get up to speed immediately without breaking existing baselines or repeating debugging already completed.

---

## Quick Start for Any AI Agent

When opening this repo with your AI assistant, start with:

> *"Read `docs/PROJECT_CONTEXT.md`, `docs/POSTER_PLAN.md`, and `docs/<YOUR_NAME>.md`. Verify all file paths before editing, strictly follow the PTQ and no-fabrication rules, and help me complete every item in my checklist."*

---

## Documentation Map (6-Person Team Split)

| File | Notebook | Purpose | Audience |
|:---|:---|:---|:---|
| [`PROJECT_CONTEXT.md`](./PROJECT_CONTEXT.md) | [`beacon_sw_gpu.ipynb`](../notebooks/beacon_sw_gpu.ipynb) | Codebase architecture, verified config, hard-won GPU/T4x2 bug fixes, strict PTQ & data rules, Git conflict-free workflow | **All 6 Agents & Humans (Read First)** |
| [`POSTER_PLAN.md`](./POSTER_PLAN.md) | — | 3-column academic poster layout, visual assets, 4-day timeline, 6-person relay pitch, Adaptive Weight Decay framing, Q&A prep | **Full Team** |
| [`ROHAN.md`](./ROHAN.md) | [`rohan_qwen_2_5_7b.ipynb`](../notebooks/rohan_qwen_2_5_7b.ipynb) | Track 1: `Qwen2.5-7B-Instruct` (`--fp16-only` calibration + merge/plots/tables), Poster Motivation & Diagnostic Box | **Rohan** |
| [`HITANSH.md`](./HITANSH.md) | [`hitansh_llama_3_1_8b.ipynb`](../notebooks/hitansh_llama_3_1_8b.ipynb) | Track 2: `Llama-3.1-8B-Instruct` gated HF setup & Kaggle `T4 x2` run (`--compare-fp16`), Poster Packer Diagram & Storage Chart | **Hitansh** |
| [Mistral-7B track](rishabh/README.md) | [`rishabh_mistral_7b.ipynb`](../notebooks/rishabh_mistral_7b.ipynb) | Track 3: Verified four-task benchmark, poster copy and super-weight handoff | **Rishabh** |
| [`SWARAJ.md`](./SWARAJ.md) | [`swaraj_ablation.ipynb`](../notebooks/swaraj_ablation.ipynb) | Track 4: 5-Row Component Ablation GPU run (`--ablation`), Poster A0 Layout, Design & Print Lead | **Swaraj** |
| [`NAITIK.md`](./NAITIK.md) | [`naitik_sw_forensics.ipynb`](../notebooks/naitik_sw_forensics.ipynb) | Track 5: Super-Weight Collapse Forensics (`verify_super_weight.py`), `super_weights.json` Qwen/Mistral sync & Per-Layer Bit-Shift Analysis | **Naitik** |
| [`SAARANG.md`](./SAARANG.md) | [`saarang_audit_backup.ipynb`](../notebooks/saarang_audit_backup.ipynb) | Track 6: `TRACKER.md`/`RESULTS_SUMMARY.md` Sync, Pre-Print JSON Audit, Backup GPU Runner, Adaptive Weight Decay Box & Pitch/Q&A Lead | **Saarang** |

---

## Ground-Truth Status Check (As of Commit `6eaeee8`)

* **Verified Complete (Local CPU + Unit Tests + Live Qwen2.5-7B GPU Quantized Run):**
  * BEACON exact solver reproduction (`scripts/common.py::bose_solve`, `< 1e-12` error).
  * `SequentialGPTQQuantizer` + `SparseSuperWeightDict` (`beacon_sw/packer.py`) with multi-GPU `balanced` sharding (`resolve_device_map`) & `--fp16-only` / `--compare-fp16` matched-harness retention.
  * Frozen optimal config (`configs/beacon_sw/final.json`): `p_floor=3, c_ceiling=7, rho=0.45, block_size=128, meta_dtype="fp16", protected_core_layers=0, preserve_super_weights=true, outlier_clip=null`.
  * Exact packed buffer storage reductions verified (`-17.42%` Qwen `5.764 GB`, `-20.58%` Llama `5.946 GB`).
  * Live **`Qwen2.5-7B-Instruct`** (`BEACON-SW` GPTQ on Kaggle `T4 x2`) observed: **`5.764 GB`** (`6.05 b/w`), **SST-2 `98.0%`** (50), **GSM8K `78.0%`** (50, +6.0 pp over BEACON), **SQuAD v2 `75.38 F1 / 60.00 EM`** (45 answerable), **CNN/DM `22.92 ROUGE-L`** (100).
  * Unit tests: **12/12 passing** (`PYTHONPATH=. pytest tests/`).
* **Remaining Sprint Work:**
  * **Rohan:** Quick ~5 min `--fp16-only` on Qwen + final merge (`plot_results.py`, `ablation.py`, `make_all.py`).
  * **Hitansh (`Llama-3.1-8B`), Swaraj (`--ablation`), Naitik (SW collapse & bit forensics), Saarang (docs sync, audit & pitch rehearsal).**

**Mistral update.** The four matched GPU comparisons are complete. [Verified experiment and supporting evidence](rishabh/EXPERIMENT.md)

---

## Kaggle (`GPU T4 x2`) Step-by-Step Setup

All 7 notebooks in `notebooks/` work out of the box on **Kaggle** (recommended free 30 GB VRAM runtime):

1. **Create & Configure Notebook:**
   * Go to `kaggle.com` → **Create** → **New Notebook**.
   * **File → Import Notebook** → upload your personal `notebooks/<your_name>_*.ipynb`.
   * Right sidebar **Session Options**:
     * **Accelerator:** Select **`GPU T4 x2`** (recommended for all 7B/8B models; required for Hitansh's `Llama-3.1-8B`).
     * **Internet:** Toggle **On** (required for HuggingFace model/dataset downloads & `pip install`).
2. **Private Repo / HuggingFace Authentication (Choose One):**
   * **Option A (Secrets — Recommended):** Click **Add-ons → Secrets** in the top menu:
     * Add `GITHUB_TOKEN` (a GitHub PAT with `repo` read access so Cell 2 clones the private repo automatically).
     * **Hitansh only:** Also add `HF_TOKEN` (from an account that accepted Meta's `Llama-3.1-8B-Instruct` license).
   * **Option B (Zero Tokens via `repo.zip`):** On the right sidebar click **+ Add Input → Upload**, upload `repo.zip`, and Cell 2 auto-detects `/kaggle/input/**/repo.zip`.
3. **Run & Download Outputs:**
   * Click **Run All** (or step through cells). Quantizing a 7B/8B model takes ~43 min on `T4 x2` and checkpoints automatically after every task.
   * The final cell packs your results into `/kaggle/working/<name>_*_outputs.zip` and prints a clickable download link (also downloadable from the right sidebar under **Output → `/kaggle/working`**).
