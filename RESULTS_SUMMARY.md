# BEACON-SW: Results Summary & Technical Report

## 1. Executive Summary & Status

**BEACON-SW (Super-Weight)** extends the BEACON quantization framework by addressing its two critical bottlenecks:
1. **The 16-bit Protected Core Overhead:** Original BEACON locked the first $\lceil 0.1 \times L \rceil$ layers in uncompressed FP16 (costing 0.93–1.31 GB alone).
2. **The 3-Bit Weakest-Link Degradation:** Non-core MLPs sinking to 3-bit caused a severe reasoning accuracy collapse on **GSM8K** (-9 to -14.5 points below uniform INT4).

### Status Breakdown:
- **Storage Reductions (PROVEN & MEASURED):** The exact packed buffer accounting and solver allocations have been executed and verified down to the single byte. All 7–8B models achieve $\mathbf{\ge 15\%}$ **storage reduction** relative to Original BEACON.
- **Empirical Accuracy Retention (ALL 3 MODELS MEASURED):** Live evaluation runs on Kaggle T4 x2 via `scripts/run_gpu_suite.py` (SST-2 logit scoring, 4-shot GSM8K, 2-shot SQuAD v2 answerable, CNN/DM ROUGE-L), with matched-harness FP16 baselines (`--fp16-only` / `fp16_matched`). Metrics are reported only once committed to `results/beacon_sw/`.

---

## 2. Primary Quantitative Storage Results (Measured)

All numbers are measured packed buffer bytes (weights + metadata scales/zero-points + sparse dictionary + biases + native embeddings/norms):

| Model | Original BEACON (GB) | BEACON-SW Target (GB) | BEACON-SW Measured (GB) | Storage Reduction (%) | Status |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Qwen2.5-7B-Instruct** | 6.980 GB | $\le$ 5.95 GB | **5.764 GB** (6.05 b/w) | **-17.42%** | **PASS** |
| **Llama-3.1-8B-Instruct** | 7.486 GB | $\le$ 6.35 GB | **5.946 GB** (5.92 b/w) | **-20.58%** | **PASS** |
| **Mistral-7B-Instruct-v0.1** | 5.899 GB | $\le$ 5.00 GB | **4.354 GB** (4.81 b/w) | **-26.18%** | **PASS** |

### 2b. Measured Task Accuracy (Matched-Harness FP16 Baseline)

BEACON-SW and FP16 are scored with the same prompts and samples (`fp16_matched`), so retention is apples-to-apples:

| Model | Task | BEACON-SW | FP16 (matched) | Retained |
|:---|:---|:---:|:---:|:---:|
| **Qwen2.5-7B-Instruct** | SST-2 (acc %) | **98.0** | 100.0 | 98.0% |
| | GSM8K (strict acc %) | **78.0** | 74.0 | 105.4% |
| | SQuAD v2 (F1 / EM) | **75.38 / 60.00** | 74.05 / 55.56 | 101.8% (F1) |
| | CNN/DM (ROUGE-L) | **22.92** | 22.58 | 101.5% |
| **Mistral-7B-Instruct-v0.1** | SST-2 (acc %) | **88.0** | 96.0 | 91.7% |
| | GSM8K (strict acc %) | **30.0** | 30.0 | 100.0% |
| | SQuAD v2 (F1 / EM) | **73.34 / 55.56** | 76.45 / 60.00 | 95.9% (F1) |
| | CNN/DM (ROUGE-L) | **25.73** | 24.91 | 103.3% |
| **Llama-3.1-8B-Instruct** | SST-2 (acc %) | **96.0** | 98.0 | 98.0% |
| | GSM8K (strict acc %) | **70.0** | 74.0 | 94.6% |
| | SQuAD v2 (F1 / EM) | **84.59 / 71.11** | 87.67 / 73.33 | 96.5% (F1) |
| | CNN/DM (ROUGE-L) | **22.41** | 24.31 | 92.2% |

Sources: `results/beacon_sw/qwen-2.5-7b__BEACON_SW.json` (commit `07a1a48`; all four Qwen tasks record `weights_gb = 5.764`) and `results/beacon_sw/mistral-7b__BEACON_SW.json` (Rishabh; all four tasks record `weights_gb = 4.354`) and `results/beacon_sw/llama-3_1-8b__BEACON_SW.json` (Hitansh; all four tasks record `weights_gb = 5.946`). Sample sizes: SST-2 50, GSM8K 50, SQuAD v2 100 (45 answerable), CNN/DM 100. Mistral-Instruct-v0.1's low absolute GSM8K (30%) is the model's own FP16 level on this harness, not a quantization loss. Note: the logged Mistral baselines (FP16 to Original BEACON in `data/`) used Instruct-v0.3, while the BEACON-SW run and its matched FP16 used Instruct-v0.1. The two share identical transformer layers (vocabulary 32,000 vs 32,768); storage is computed on the v0.3 shapes for both sides, and retention is v0.1 vs v0.1 (details: `results/beacon_sw/preprint_audit.md` section 3e). With 50-example tasks one question equals 2 points, so gaps of 2–4 points are within sampling noise.

---

## 3. Storage Breakdown: Where Did the Bytes Go?

Comparing **Original BEACON** (four-task average, `results/beacon_sw/layer_bit_forensics.json`) vs. **BEACON-SW** on Qwen2.5-7B:
- **16-bit Protected Core:** Saved **0.932 GB** by dissolving layers 0–1 into quantized layers, protected by the sparse super-weight dictionary.
- **Blockwise Metadata:** **0.379 GB -> 0.204 GB** (-0.175 GB) by keeping Block-128 but storing scales/mins in FP16 instead of FP32 (0.50 -> 0.25 b/w overhead).
- **Sparse Super-Weight Footprint:** **48 bytes** (top-6 super weights x 8 B), recorded in both the main runs and the ablation JSON.
- **Quantized Weight Payload:** **3.488 GB -> 3.379 GB** (-0.109 GB): p=3 floor (no 3-bit MLPs) with rho=0.45 budget, now also covering the former core layers.
- **3-Bit Elimination:** Original BEACON assigned 3 bits to 17–18 Qwen MLP layers (18–20 on Mistral and Llama); BEACON-SW's p=3 floor leaves **0** sub-4-bit layers on all three models.
- **Net Storage Impact:** 6.980 GB -> **5.764 GB** (-1.216 GB = 0.932 core + 0.175 metadata + 0.109 payload), **-17.42%**. Mistral and Llama: 1.309 GB core + 0.177 GB metadata + 0.059 / 0.055 GB payload.

---

### 3b. Super-Weight Collapse Check (fp16, Kaggle T4 x2)

| Model | Super weight zeroed | PPL baseline | PPL zeroed | PPL restored |
|:---|:---|:---:|:---:|:---:|
| Mistral-7B-v0.1 (**base**) | L1 [2070, 7310] | 6.42 | **4,300.98** | 6.42 |
| Mistral-7B-Instruct-v0.1 | L1 [2070, 7310] | 8.74 | 9.69 | 8.74 |
| Qwen2.5-7B-Instruct | L26 [458, 5891] (top-1) | 7.24 | 8.38 | 7.24 |

Zeroing one scalar collapses the **base** Mistral model (Yu et al.'s coordinate, reproduced). The Instruct models we benchmark are far more robust, so we do not claim single-weight collapse for them.

Source: `results/beacon_sw/layer_bit_forensics.json` + `sw_collapse_logs.md` (Naitik).

---

## 4. Component Ablation on Qwen2.5-7B (5 Rows)

Measured on Kaggle T4 x2, 50 samples/task, top-6 super weights (48 B). Source: `results/beacon_sw/ablation_qwen25_7b.json` (Swaraj). "% Saved" is relative to Row 1 (6.995 GB).

| Row | Configuration | Quantizer | Core (16b) | SW Preserved | Block / Meta | $(p,c)$ | Packed GB | % Saved | b/w | SST-2 | GSM8K |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **1** | **Original BEACON** (logged) | -- | 2 layers | No | 128 / FP32 | (2, 7) | 6.995 GB | 0.0% | 7.35 | 92.75* | 72.00* |
| **2** | **Dissolve Core w/o SW** | RTN | 0 layers | No | 128 / FP32 | (2, 7) | 6.358 GB | -9.1% | 6.68 | 96.00 | 76.00 |
| **3** | **Row 2 + SW Preservation** | RTN | 0 layers | Yes (FP16) | 128 / FP32 | (2, 7) | 6.358 GB | -9.1% | 6.68 | 96.00 | 72.00 |
| **4** | **Row 3 + Clip + Block-512/FP16** | RTN | 0 layers | Yes (FP16) | 512 / FP16 | (2, 7) | 6.001 GB | -14.2% | 6.30 | **58.00** | **0.00** |
| **5** | **Final BEACON-SW** | GPTQ | 0 layers | Yes (FP16) | 128 / FP16 | (3, 7) | **5.764 GB** | **-17.6%** | **6.05** | **98.00** | **78.00** |

\* Row 1 is the logged Original BEACON baseline (`data/qwen-2.5-7b__BOSESIR.json`) from a different evaluation harness, so it is a reference point, not a matched comparison with Rows 2-5.

**What the ablation shows:**
- **Dissolving the 16-bit core is safe** on Qwen2.5-7B-Instruct (Row 2 does not collapse).
- **SW preservation makes no measurable difference** on this Instruct model: Row 3 vs Row 2 is 2 GSM8K questions out of 50, within noise, consistent with the collapse check in Section 3b. At 48 bytes it is kept as cheap insurance.
- **Block-512 + 99.95% percentile clipping collapses the model** (SST-2 near chance, GSM8K 0%), which is the main evidence for Block-128.
- **Row 5 is the best row at the smallest size** and matches the main Qwen run exactly (98 / 78). It changes several settings at once (p=3, rho=0.45, FP16 metadata, GPTQ), so it shows the combined system rather than isolating one cause.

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
