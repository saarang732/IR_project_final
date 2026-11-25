# BEACON-SW: AI Agent Context, Architecture & Engineering Guardrails

**STOP & READ CAREFULLY:** This file contains the exact verified architecture, hard-won debugging discoveries, and strict constraints for any AI agent working on this repository.

---

## 1. Project Goal & Non-Negotiable Constraints

We are extending **BEACON** (*Bose–Einstein Allocation of Capacity Over Network Layers*) with **Super-Weight Preservation (BEACON-SW)** to cut storage by **$\ge 15\%$** relative to original BEACON on 7B–8B LLMs while preserving task accuracy and closing the **GSM8K** reasoning gap against uniform INT4.

### Strict Rules for All Agents
1. **Strict Post-Training Quantization (PTQ) Only:**
   * **NEVER** implement training, LoRA, QAT, gradient updates, or Adaptive Weight Decay training loops in the BEACON-SW pipeline.
   * Note on **Adaptive Weight Decay** (`https://machinelearning.apple.com/research/adaptive-weight`): It is a training-time $\ell_2$ regularization optimizer technique. Reference it ONLY conceptually in documentation/poster Related Work & Future Work (contrasting training-time norm control vs. PTQ outlier isolation).
2. **Zero Metric Fabrication:**
   * **NEVER** hardcode, estimate, or interpolate task accuracy scores (`sst2_acc`, `gsm8k_strict_acc`, `squad_f1`, `rougeL`). Every accuracy score must come from a real GPU evaluation saved by `scripts/run_gpu_suite.py` (or `ablation.py`).
   * Keep unexecuted metrics clearly marked `--` / `NaN` / `Pending GPU Execution`.
3. **Never Modify Original Baselines:**
   * Do **NOT** overwrite `data/*__M0*`, `data/*__M1*`, `data/*__M2*`, `data/*__M3*`, or `data/*__BOSESIR*` JSON files.
   * Only write new BEACON-SW outputs to `results/beacon_sw/` and `data/*__BEACON_SW*`.
4. **Exact Buffer Byte Accounting:**
   * Storage numbers MUST match BEACON's byte accounting implemented in `beacon_sw/packer.py::audit_packed_storage` (quantized weight payload + per-block scale/min metadata + sparse FP16 super-weight dictionary at 8 bytes/entry + biases + native embeddings/norms).
5. **Do Not Push Without User Confirmation:**
   * Always verify locally and ask your teammate before running `git commit` / `git push` unless explicitly instructed.

---

## 2. Repository Structure & Verified Entrypoints

```text
IR-_BoseMem-Memory-Condensation/
├── beacon_sw/
│   ├── super_weight.py      # Phase 2: Forward hooks on mlp.down_proj -> (layer, row, col)
│   ├── packer.py            # Phase 3: Quantizer, SparseSuperWeightDict, audit_packed_storage()
│   ├── counterfactuals.py   # Phase 4: Zero-cost solver sweep using data/ energy landscapes
│   ├── ablation.py          # Phase 5: 5-row Qwen2.5-7B component ablation definitions & LaTeX table
│   └── plot_results.py      # Phase 6: fig_pareto_sw.pdf/.png, fig_storage_breakdown.pdf/.png, tab_main.tex
├── configs/beacon_sw/
│   ├── final.json           # Frozen BEACON-SW config (DO NOT change without team sync!)
│   └── super_weights.json   # Reference super-weight coordinates per model
├── scripts/
│   ├── common.py            # Original BEACON data loader, exact solver bose_solve(), PRIMARY metric keys
│   ├── run_gpu_suite.py     # Resumable HuggingFace GPU benchmark runner (--dry-run supported)
│   ├── verify_super_weight.py # Zero-out super-weight sanity check (text collapse vs restoration)
│   ├── dry_pack_audit.py    # Exact byte breakdown comparison across models
│   ├── make_all.py          # Regenerates baseline BEACON figures/tables + numbers.tex
│   └── make_colab_nb.py     # Generates notebooks/beacon_sw_gpu.ipynb
├── data/                    # Logged baselines + mirrored __BEACON_SW.json checkpoints
├── results/beacon_sw/       # Per-model GPU checkpoints written by CheckpointManager
├── figures/                 # Output PDF & 300 DPI PNG plots
├── tables/                  # Output tab_main.tex, tab_ablation.tex
└── tests/                   # CPU unit tests (pytest tests/ -> 12/12 passing)
```

---

## 3. Frozen Production Configuration (`configs/beacon_sw/final.json`)

```json
{
  "p_floor": 3,
  "c_ceiling": 7,
  "rho": 0.45,
  "block_size": 128,
  "meta_dtype": "fp16",
  "protected_core_layers": 0,
  "preserve_super_weights": true,
  "outlier_clip": null,
  "clip_threshold": 99.95
}
```
* Note: `p_floor=3` maps to **4-bit minimum** (`QUANTA_TO_BITS[3] = 4`), eliminating 3-bit MLPs that ruined GSM8K in original BEACON.
* `top_k=6` super weights preserved in FP16 (`6 * 8 = 48 bytes` sparse footprint).

### Verified Packed Buffer Storage (`beacon_sw/counterfactuals.py` & `packer.py`)
| Model Key (`HF Repo`) | Original BEACON | Target | BEACON-SW Measured | % Saved |
|:---|:---:|:---:|:---:|:---:|
| `qwen-2.5-7b` (`Qwen/Qwen2.5-7B-Instruct`) | 6.980 GB | $\le 5.95\text{ GB}$ | **5.764 GB** (`6.05 b/w`) | **-17.42%** |
| `mistral-7b` (`mistralai/Mistral-7B-Instruct-v0.1`) | 5.899 GB | $\le 5.00\text{ GB}$ | **4.375 GB** (`4.83 b/w`) | **-25.84%** |
| `llama-3_1-8b` (`meta-llama/Meta-Llama-3.1-8B-Instruct`) | 7.486 GB | $\le 6.35\text{ GB}$ | **5.946 GB** (`5.92 b/w`) | **-20.58%** |

---

## 4. Critical Engineering Pitfalls Already Solved (DO NOT RE-INTRODUCE!)

Previous debugging sessions solved **six major bugs**; preserve these fixes carefully:

1. **Why `outlier_clip=null` and `block_size=128` (Local Empirical Proof on `Qwen2.5-0.5B-Instruct`):**
   * Originally `final.json` used `block_size=512` + `outlier_clip="percentile", clip_threshold=99.95`, which gave **0.0% accuracy** on `Qwen2.5-7B-Instruct` in Colab!
   * Controlled ablations on `Qwen2.5-0.5B-Instruct` (50 SST-2 samples + PPL) proved:
     * `FP16 Baseline`: PPL `48.40` | SST-2 `90.0%`
     * `Orig BEACON (128/fp32/core=2/noClip)`: PPL `53.30` | SST-2 **`92.0%`**
     * `BEACON-SW (128/fp16/core=0/noClip/SW6)`: PPL **`54.28`** | SST-2 **`92.0%`** (Zero degradation!)
     * `zscore=8`: PPL degraded to `62.81`
     * `block_size=512 (noClip)`: SST-2 collapsed to **`12.0%`** (PPL `72.74`)
     * `percentile 99.95%`: SST-2 collapsed to **`0.0%`** (tensor-wide percentile clips Qwen's structured outlier weights)
   * **Rule:** NEVER turn `outlier_clip` back on or change `final.json` to `block_size=512`!

2. **FP16 Scale Underflow $\rightarrow$ NaN Poisoning (`beacon_sw/packer.py`):**
   * Constant/near-zero blocks previously clamped `scales` to `1e-8` *before* `.half()`, underflowing to `0.0` in FP16 and dividing by zero (`NaN`).
   * **Fix:** All quantization runs in `float32`, converts `scales`/`b_min` to `fp16` if requested, clamps `scales >= 1e-5` **after** `.half()`, then casts back to original dtype. Covered by `tests/test_packer.py::test_fp16_zero_block_no_nan`.

3. **Do NOT Cap T4 GPU Memory with `max_memory={0: "12GiB", "cpu": "24GiB"}`:**
   * Setting a 12 GiB cap forces `accelerate` to offload layers to CPU and **swap ~500 MB across PCIe on every single generated token** (turning a 90-second run into a 2-hour stall!).
   * `scripts/run_gpu_suite.py` automatically picks `device_map="balanced"` on multi-GPU nodes (such as Kaggle `T4 x2`, keeping `> 7 GB` free VRAM on every GPU for fast CUDA Cholesky) and `"auto"` on single GPUs without `max_memory`.
   * **Important exception for Llama-3.1-8B (`16.06 GB` FP16):** Fits cleanly on **Kaggle `GPU T4 x2`** (30 GB total VRAM across 2 GPUs), **24 GB GPUs** (RTX 3090/4090/L4/A10G), or **A100**, whereas a single 15 GB Colab T4 lacks VRAM for unquantized 8B FP16 weights!

4. **`torch.quantile` 16.7M Element Kernel Limit (`beacon_sw/packer.py`):**
   * For Row 4 ablation (which explicitly tests `percentile` clipping), MLP weights have 67.8M elements $> 2^{24}$. `clip_outliers` subsamples uniformly to 1M elements before calling `torch.quantile`.

* **Verified PTQ Quantizer (`SequentialGPTQQuantizer` in `beacon_sw/packer.py`, default in `run_gpu_suite.py`):**
  * Uses closed-form sequential Block-128 GPTQ inverse-Hessian error compensation (`--quant-method gptq`) combined with sparse FP16 Super-Weight preservation (`top_k=6`, 48 bytes) — adding **0 extra storage bytes** and requiring **0 gradient updates** (100% strict PTQ).
  * Automatically offloads unused embeddings/`lm_head` + tail layers temporarily during CUDA Cholesky and falls back gracefully to CPU Cholesky if free VRAM is low.
  * Local 100-sample `Qwen2.5-0.5B` validation proved `GPTQ-BEACON-SW` achieved **PPL 52.01** (beating Original BEACON's `53.30`) and **92.0% SST-2** (matching FP16 `92.0%`).
  * `RealTaskEvaluator` now uses logit scoring for SST-2, 4-shot concise prompting (`stop_strings`, float equality `26.00 == 26`) for GSM8K, 2-shot extraction for SQuAD v2, and proper ROUGE-L F1 for CNN/DM.

5. **Canonical HuggingFace Dataset IDs:**
   * Newer `huggingface_hub` requires `namespace/name`: always use `"openai/gsm8k"`, `"nyu-mll/glue"`, `"rajpurkar/squad_v2"`, `"abisee/cnn_dailymail"`.
   * Instruct models require `tokenizer.apply_chat_template` + `max_new_tokens=256` on GSM8K (raw completion + 64 tokens gave `0.0%` even on unquantized FP16!).

6. **Accelerate `meta` Tensor Guards & VRAM Cleanup:**
   * `beacon_sw/super_weight.py` and `scripts/run_gpu_suite.py` guard against `getattr(w, "is_meta", False)`. Always call `gc.collect(); torch.cuda.empty_cache()` between models.

---

## 5. Git Conflict-Free Collaboration Workflow

To prevent merge conflicts across 6 teammates running GPUs and editing docs simultaneously:
1. Always `git pull origin main` before starting work.
2. **Each person edits/writes ONLY their own checkpoint & deliverable files:**
   * **Rohan:** `results/beacon_sw/qwen-2.5-7b__BEACON_SW.json` & `data/qwen-2.5-7b__BEACON_SW.json` + final merge `figures/*` & `tables/tab_main.tex`
   * **Hitansh:** `results/beacon_sw/llama-3_1-8b__BEACON_SW.json` & `data/llama-3_1-8b__BEACON_SW.json` (+ `llama-3_1-8b` entry in `super_weights.json`)
   * **Rishabh:** `results/beacon_sw/mistral-7b__BEACON_SW.json` & `data/mistral-7b__BEACON_SW.json` (+ `mistral-7b` Instruct note in `super_weights.json`)
   * **Swaraj:** `results/beacon_sw/ablation_qwen25_7b.json` & `tables/tab_ablation.tex` (+ A0 poster layout/print template)
   * **Naitik:** `results/beacon_sw/sw_collapse_logs.md`, `results/beacon_sw/layer_bit_forensics.json`, `configs/beacon_sw/super_weights.json` (`qwen-2.5-7b` verified top-6 coords)
   * **Saarang:** `TRACKER.md`, `RESULTS_SUMMARY.md`, `results/beacon_sw/preprint_audit.md` (and agrees before acting as GPU backup!)
3. Only **Rohan** commits shared binary `figures/*` and `tables/tab_main.tex` after running `python beacon_sw/plot_results.py` once checkpoints merge (teammates can preview figures locally without committing `figures/`).
4. Before committing any code change, run:
   ```bash
   PYTHONPATH=. pytest tests/
   PYTHONPATH=. python scripts/run_gpu_suite.py --dry-run
   ```

---

## 6. Reference Papers Cited in This Project
1. **BEACON:** *Bose–Einstein Allocation of Capacity Over Network Layers* (base repo / `README.md`).
2. **The Super Weight in Large Language Models** (*Yu et al., Apple ML Research*, `https://machinelearning.apple.com/research/the-super-weight`).
3. **Adaptive Weight Decay** (*Apple ML Research / NeurIPS*, `https://machinelearning.apple.com/research/adaptive-weight`) — cited conceptually / as future QAT work only (NOT implemented, keeping strict PTQ).
