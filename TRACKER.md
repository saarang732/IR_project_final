# BEACON-SW (Super-Weight) Implementation & Verification Tracker

## Overview
- **Objective:** Extend BEACON with Super-Weight (SW) preservation, dissolving the 16-bit protected core, Block-128 packing with FP16 metadata, Sequential GPTQ error compensation (no outlier clipping), and counterfactual bit allocation optimization.
- **Quantitative Targets:**
  - `Qwen2.5-7B-Instruct`: 7.00 GB -> <= 5.95 GB (>= 15.0% reduction)
  - `Llama-3.1-8B-Instruct`: 7.45-7.51 GB -> <= 6.35 GB (>= 15.0% reduction)
  - `Mistral-7B`: 5.88-5.91 GB -> <= 5.00 GB (>= 15.0% reduction)
  - Maintain/improve task retention & recover GSM8K accuracy relative to uniform INT4.
  - Strict Post-Training Quantization (PTQ) - no retraining loops.
  - Measured packed buffer bytes matching BEACON's exact accounting.

---

## Phase Checklist

### Phase 1: Repository Audit & Workspace Organization
- [x] Inspect repository structure (`scripts/common.py`, `scripts/make_all.py`, `data/`).
- [x] Create non-destructive directories (`beacon_sw/`, `configs/beacon_sw/`, `results/beacon_sw/`, `tests/`, `notebooks/`).
- [x] Create local CPU environment with PyTorch, NumPy, SciPy, Matplotlib, pytest.
- [x] Verify baseline allocation reproduction with `scripts/common.py` `bose_solve` to `< 1e-12` tolerance (measured: max diff `5.33e-15` on `n`, `1.11e-16` on `mu`).
- [x] Initialize live `TRACKER.md`.

### Phase 2: Super Weight Detection (`beacon_sw/super_weight.py`)
- [x] Implement single-forward-pass Super Weight detector with forward hooks on `mlp.down_proj`.
- [x] Map extreme activation spikes back to `(layer_idx, row, col)` scalar weight coordinates.
- [x] Implement sanity check script zeroing out detected coordinates to verify perplexity/generation collapse (`scripts/verify_super_weight.py`).
- [x] Align reference coordinates for `Mistral-7B v0.1` (layer 1, coordinate `[2070, 7310]`), `Llama-3.1-8B`, `Qwen2.5-7B`.
- [x] Save detected coordinates to `configs/beacon_sw/super_weights.json`.
- [x] CPU pytest unit tests on tiny synthetic transformer (`tests/test_super_weight.py`) passed 3/3 in 0.73s.
- [x] Verified `--dry-run` synthetic test: collapse delta `168.44`, restoration error `0.0`.

### Phase 3: Super-Weight-Aware Quantizer & Packer (`beacon_sw/packer.py`)
- [x] Implement `--preserve-super-weights` (sparse FP16 dictionary extraction/restoration).
- [x] Implement `--protected-core-layers 0` (dissolve 16-bit core layers).
- [x] Implement `--outlier-clip <method>` (percentile and z-score clipping).
- [x] Implement `--block-size {128, 256, 512}` and `--meta-dtype {fp32, fp16}`.
- [x] Implement exact packed buffer accounting function matching BEACON standard.
- [x] Run dry-pack storage audit on `Qwen2.5-7B`, `Mistral-7B`, and `Llama-3.1-8B` (`scripts/dry_pack_audit.py`).
- [x] CPU pytest unit tests (`tests/test_packer.py`) passed 4/4 in 0.75s.

### Phase 4: Solver Counterfactuals & Config Selection (`beacon_sw/counterfactuals.py`)
- [x] Zero-cost counterfactual sweeps on logged `data/` energy landscapes (`beacon_sw/counterfactuals.py`):
  - Floor `p = 3` (4-bit MLP floor)
  - Ceiling `c in {5, 7}`
  - Budget fraction `rho in {0.35, 0.40, 0.45, 0.50}`
  - Block sizes `{128, 256, 512}`, meta dtype `{fp32, fp16}`
- [x] Exact packed GB and effective bpw calculated across all grid points.
- [x] Selected top candidates and froze primary BEACON-SW configuration to `configs/beacon_sw/final.json` (`p=3, c=7, rho=0.45, block_size=128, meta_dtype=fp16, protected_core_layers=0, preserve_super_weights=true, outlier_clip=null`).

### Phase 5: Full Benchmarks & Component Ablation (`beacon_sw/ablation.py`)
- [x] Packaged benchmark pipeline for remote GPU execution (`scripts/run_gpu_suite.py`, `run_gpu.sh`).
- [x] Created Colab/Kaggle notebook (`notebooks/beacon_sw_gpu.ipynb`).
- [x] Implemented per-task resumable checkpointing to `results/beacon_sw/` and `data/`.
- [x] Implemented `--dry-run` flag runnable locally on CPU with synthetic model (verified complete execution in 1s).
- [x] 5-row component ablation pipeline on Qwen2.5-7B (`beacon_sw/ablation.py`, `tables/tab_ablation.tex`, `results/beacon_sw/ablation_qwen25_7b.json`):
  - Row 1 (Original BEACON): 6.995 GB, SST-2: 92.75%, GSM8K: 72.00% (logged baseline, data/qwen-2.5-7b__BOSESIR.json)
  - Row 2 (Dissolve core, no SW, RTN): 6.358 GB, SST-2: 96.00%, GSM8K: 76.00%
  - Row 3 (+ SW preservation, RTN): 6.358 GB, SST-2: 96.00%, GSM8K: 72.00%
  - Row 4 (+ Percentile 99.95% clip + Block-512/FP16, RTN): 6.001 GB, SST-2: **58.00%**, GSM8K: **0.00%** (collapse)
  - Row 5 (Final BEACON-SW, p=3/c=7/rho=0.45, Block-128/FP16, no clip, GPTQ): **5.764 GB**, SST-2: **98.00%**, GSM8K: **78.00%** (identical to Rohan's main run)
  - Rows 2-5 measured on Kaggle T4 x2, 50 samples/task, top-6 SWs (48 B) — `results/beacon_sw/ablation_qwen25_7b.json` (Swaraj). Row 1 is the logged BEACON baseline from a different harness, so Row 1 vs Rows 2-5 is not a matched comparison.
  - Findings: dissolving the core is safe; SW preservation makes no measurable difference on this Instruct model (Row 3 vs Row 2 = 2 GSM8K questions, within noise); Block-512 + clipping collapses the model; Row 5 is the best row at the smallest size but changes several settings at once (p=3, rho=0.45, FP16 meta, GPTQ).

### Phase 6: Plots & Presentation Assets
- [x] Quality vs. Storage Pareto Frontier (`figures/fig_pareto_sw.pdf` & `.png`).
- [x] Storage Breakdown Stacked Bar Chart (`figures/fig_storage_breakdown.pdf` & `.png`).
- [x] Figures/tables regenerated after merging all 6 tracks (Rohan, `9db8bb3`).
- [x] Pre-print audit must-fix items resolved (`05c51eb`): storage chart from forensics JSON, Qwen icd10 cleanup (6.05 b/w), matched FP16 rows in `tab_main.tex`. See `results/beacon_sw/preprint_audit.md`.
- [x] Comprehensive technical report in `RESULTS_SUMMARY.md`.
- [x] Final A0 poster (`docs/swaraj/poster.pdf`, `9631bd6`) audited number-by-number and signed off for print (`results/beacon_sw/preprint_audit.md`).

---

## Final Quantitative Metrics Summary
- **Qwen2.5-7B:** 6.980 GB -> **5.764 GB** (6.05 b/w, **-17.42%**, <= 5.95 GB target: **PASSED**)
- **Mistral-7B:** 5.899 GB -> **4.354 GB** (4.81 b/w, **-26.18%**, <= 5.00 GB target: **PASSED**)
- **Llama-3.1-8B:** 7.486 GB -> **5.946 GB** (5.92 b/w, **-20.58%**, <= 6.35 GB target: **PASSED**)
- **Task Accuracy (BEACON-SW vs matched-harness FP16):**
  - Qwen2.5-7B (`results/beacon_sw/qwen-2.5-7b__BEACON_SW.json`): SST-2 **98.0%** vs 100.0% | GSM8K **78.0%** vs 74.0% | SQuAD v2 **75.38 F1 / 60.00 EM** vs 74.05 F1 / 55.56 EM | CNN/DM **22.92 ROUGE-L** vs 22.58.
  - Mistral-7B-Instruct-v0.1 (`results/beacon_sw/mistral-7b__BEACON_SW.json`, Rishabh): SST-2 **88.0%** vs 96.0% | GSM8K **30.0%** vs 30.0% | SQuAD v2 **73.34 F1 / 55.56 EM** vs 76.45 F1 / 60.00 EM | CNN/DM **25.73 ROUGE-L** vs 24.91. (50 / 50 / 100 [45 answerable] / 100 examples.)
  - Llama-3.1-8B-Instruct (`results/beacon_sw/llama-3_1-8b__BEACON_SW.json`, Hitansh): SST-2 **96.0%** vs 98.0% | GSM8K **70.0%** vs 74.0% | SQuAD v2 **84.59 F1 / 71.11 EM** vs 87.67 F1 / 73.33 EM | CNN/DM **22.41 ROUGE-L** vs 24.31. (50 / 50 / 100 [45 answerable] / 100 examples.)
  - Llama super weight: measured primary L1 [788, 2427] replaces the old placeholder coordinates in `configs/beacon_sw/super_weights.json` (Hitansh).
- **3-Bit Elimination:** Original BEACON had 3-bit MLP layers on every model (Qwen 17–18, Mistral 18–20, Llama 18–20 depending on task); BEACON-SW has **0** on all three. Dissolving the 16-bit core frees 0.932 GB (Qwen) and 1.309 GB (Mistral, Llama).
- **Super-Weight Collapse (fp16, Kaggle T4 x2):** Mistral-7B **base** L1 [2070, 7310]: PPL 6.42 -> 4,300.98 when zeroed, restored exactly to 6.42. Instruct models are far more robust: Mistral-Instruct 8.74 -> 9.69, Qwen2.5-7B-Instruct 7.24 -> 8.38. Sparse SW dictionary = **48 bytes** (top-6 x 8 B).
  - Source: `results/beacon_sw/layer_bit_forensics.json` + `sw_collapse_logs.md` (Naitik).
  - Note: logged uniform-INT4 GSM8K (Qwen 86.50, `data/*__M1.json`) used a different harness and is not directly comparable to these numbers.
- **Unit Test Coverage:** 12 passed (`PYTHONPATH=. pytest tests/`)


---

## Logged Commands & Execution Results
* **Environment Setup:** `.venv/bin/python` (Python 3.12, PyTorch 2.15.0+cpu, NumPy 2.5.4, SciPy 1.18.1, Matplotlib 3.11.2).
* **Solver Baseline Reproduction:** `python -c "...assert max_diff_n < 1e-12..."` -> PASSED (max `n` error: `5.33e-15`, max `mu` error: `1.11e-16`).
