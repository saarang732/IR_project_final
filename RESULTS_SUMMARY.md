# BEACON-SW: Results Summary & Technical Report

## 1. Executive Summary & Status

**BEACON-SW (Super-Weight)** extends the BEACON quantization framework by addressing its two critical bottlenecks:
1. **The 16-bit Protected Core Overhead:** Original BEACON locked the first $\lceil 0.1 \times L \rceil$ layers in uncompressed FP16 (costing 0.93–1.31 GB alone).
2. **The 3-Bit Weakest-Link Degradation:** Non-core MLPs sinking to 3-bit caused a severe reasoning accuracy collapse on **GSM8K** (-9 to -14.5 points below uniform INT4).

### Status Breakdown:
- **Storage Reductions (PROVEN & MEASURED):** The exact packed buffer accounting and solver allocations have been executed and verified down to the single byte. All 7–8B models achieve $\mathbf{\ge 15\%}$ **storage reduction** relative to Original BEACON.
- **Empirical Accuracy Retention (Qwen2.5-7B MEASURED; Mistral & Llama IN PROGRESS):** Live evaluation runs on Kaggle T4 x2 via `scripts/run_gpu_suite.py` (SST-2 logit scoring, 4-shot GSM8K, 2-shot SQuAD v2 answerable, CNN/DM ROUGE-L), with matched-harness FP16 baselines (`--fp16-only` / `fp16_matched`). Metrics are reported only once committed to `results/beacon_sw/`.

---

## 2. Primary Quantitative Storage Results (Measured)

All numbers are measured packed buffer bytes (weights + metadata scales/zero-points + sparse dictionary + biases + native embeddings/norms):

| Model | Original BEACON (GB) | BEACON-SW Target (GB) | BEACON-SW Measured (GB) | Storage Reduction (%) | Status |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Qwen2.5-7B-Instruct** | 6.980 GB | $\le$ 5.95 GB | **5.764 GB** (6.05 b/w) | **-17.42%** | **PASS** |
| **Llama-3.1-8B-Instruct** | 7.486 GB | $\le$ 6.35 GB | **5.946 GB** (5.92 b/w) | **-20.58%** | **PASS** |
| **Mistral-7B-Instruct-v0.1** | 5.899 GB | $\le$ 5.00 GB | **4.375 GB** (4.83 b/w) | **-25.84%** | **PASS** |

### 2b. Measured Task Accuracy (Matched-Harness FP16 Baseline)

BEACON-SW and FP16 are scored with the same prompts and samples (`fp16_matched`), so retention is apples-to-apples:

| Model | Task | BEACON-SW | FP16 (matched) | Retained |
|:---|:---|:---:|:---:|:---:|
| **Qwen2.5-7B-Instruct** | SST-2 (acc %) | **98.0** | 100.0 | 98.0% |
| | GSM8K (strict acc %) | **78.0** | 74.0 | 105.4% |
| | SQuAD v2 (F1 / EM) | **75.38 / 60.00** | 74.05 / 55.56 | 101.8% (F1) |
| | CNN/DM (ROUGE-L) | **22.92** | 22.58 | 101.5% |
| **Mistral-7B-Instruct-v0.1** | all 4 tasks | *Pending GPU (Rishabh)* | *Pending* | -- |
| **Llama-3.1-8B-Instruct** | all 4 tasks | *Pending GPU (Hitansh)* | *Pending* | -- |

Source: `results/beacon_sw/qwen-2.5-7b__BEACON_SW.json` (commit `07a1a48`). All four evaluated Qwen tasks record `weights_gb = 5.764`.

---

## 3. Storage Breakdown: Where Did the Bytes Go?

Comparing **Original BEACON** vs. **BEACON-SW** on Qwen2.5-7B:
- **16-bit Protected Core:** Saved **0.932 GB** by dissolving layers 0–1 into quantized layers, protected by the sparse super-weight dictionary.
- **Blockwise Metadata:** **0.379 GB -> 0.204 GB** (-0.175 GB) by keeping Block-128 but storing scales/mins in FP16 instead of FP32 (0.50 -> 0.25 b/w overhead).
- **Sparse Super-Weight Footprint:** **16 bytes** in the committed ablation JSON (see audit note).
- **Quantized Weight Payload:** **3.503 GB -> 3.379 GB** (-0.124 GB): p=3 floor (no 3-bit MLPs) with rho=0.45 budget.
- **Net Storage Impact:** 6.995 GB (Row 1 recomputed) -> **5.764 GB** (-1.231 GB); **-17.42%** vs logged Original BEACON 6.980 GB.

---

## 4. Component Ablation on Qwen2.5-7B (5 Rows)

Measured packed buffer bytes and evaluation status:

| Row | Configuration | Core (16b) | SW Preserved | Block / Meta | $(p,c)$ | Packed GB | % Saved | b/w | Accuracy Status |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **1** | **Original BEACON** | 2 layers | No | 128 / FP32 | (2, 7) | 6.995 GB | 0.0% | 7.35 | SST-2: 92.75%, GSM8K: 72.00% (Logged Baseline) |
| **2** | **Dissolve Core w/o SW** | 0 layers | No | 128 / FP32 | (2, 7) | 6.329 GB | -9.5% | 6.65 | *Pending GPU (Swaraj)* |
| **3** | **Row 2 + SW Preservation** | 0 layers | Yes (FP16) | 128 / FP32 | (2, 7) | 6.329 GB | -9.5% | 6.65 | *Pending GPU (Swaraj)* |
| **4** | **Row 3 + Clip + Block-512/FP16** | 0 layers | Yes (FP16) | 512 / FP16 | (2, 7) | 5.972 GB | -14.6% | 6.27 | *Pending GPU (Swaraj)* |
| **5** | **Final BEACON-SW (GPTQ)** | 0 layers | Yes (FP16) | 128 / FP16 | (3, 7) | **5.764 GB** | **-17.6%** | **6.05** | *Pending GPU (Swaraj)* |

---

## 5. Live Evaluation Instructions on Cloud GPU

To execute the live inference and measure the true empirical accuracy scores on real HuggingFace weights:
1. Open Kaggle (`GPU T4 x2`, recommended; required for Llama-3.1-8B FP16) or Google Colab. Setup steps are in [docs/README.md](docs/README.md).
2. Open the notebook for your track and run its cells top to bottom:

   | Track | Notebook | Output |
   |:---|:---|:---|
   | Rohan (Qwen2.5-7B) | [notebooks/rohan_qwen_2_5_7b.ipynb](notebooks/rohan_qwen_2_5_7b.ipynb) | `results/beacon_sw/qwen-2.5-7b__BEACON_SW.json` |
   | Hitansh (Llama-3.1-8B) | [notebooks/hitansh_llama_3_1_8b.ipynb](notebooks/hitansh_llama_3_1_8b.ipynb) | `results/beacon_sw/llama-3_1-8b__BEACON_SW.json` |
   | Rishabh (Mistral-7B) | [notebooks/rishabh_mistral_7b.ipynb](notebooks/rishabh_mistral_7b.ipynb) | `results/beacon_sw/mistral-7b__BEACON_SW.json` |
   | Swaraj (Ablation) | [notebooks/swaraj_ablation.ipynb](notebooks/swaraj_ablation.ipynb) | `results/beacon_sw/ablation_qwen25_7b.json`, `tables/tab_ablation.tex` |
   | Naitik (SW Forensics) | [notebooks/naitik_sw_forensics.ipynb](notebooks/naitik_sw_forensics.ipynb) | `results/beacon_sw/layer_bit_forensics.json`, `results/beacon_sw/sw_collapse_logs.md` |
   | Saarang (Audit / Backup) | [notebooks/saarang_audit_backup.ipynb](notebooks/saarang_audit_backup.ipynb) | `results/beacon_sw/preprint_audit.md` |

   The general all-models notebook [notebooks/beacon_sw_gpu.ipynb](notebooks/beacon_sw_gpu.ipynb) is kept for reference.
3. Each model run uses `--compare-fp16` (or `--fp16-only` for an existing checkpoint) so a matched-harness `fp16_matched` baseline is saved next to the BEACON-SW metrics, for example:
   ```bash
   python scripts/run_gpu_suite.py --device cuda --models <model_key> --tasks sst2 gsm8k --eval-samples 50 --fp16-only
   python scripts/run_gpu_suite.py --device cuda --models <model_key> --tasks squad_v2 summarization --eval-samples 100 --fp16-only
   ```
4. The runner downloads the real test datasets from HuggingFace (`openai/gsm8k`, `nyu-mll/glue` sst2, `rajpurkar/squad_v2`, `abisee/cnn_dailymail`), runs inference through the quantized model in VRAM, scores the answers, and writes the measured numbers into `results/beacon_sw/` (mirrored to `data/*__BEACON_SW.json`).
