# Track 4: Swaraj — Component Ablation, Docs Sync & Poster Layout/Print Lead

**First:** Read [`docs/PROJECT_CONTEXT.md`](./PROJECT_CONTEXT.md) and [`docs/POSTER_PLAN.md`](./POSTER_PLAN.md).

---

## 1. Your Scope & Ownership

1. **5-Row Component Ablation GPU Execution (`Qwen2.5-7B-Instruct` on `SST-2` + `GSM8K`):**
   * Quantify the causal contribution of each BEACON-SW design choice defined in `beacon_sw/ablation.py::ABLATION_DEFINITIONS`.
2. **Documentation & Table Sync:**
   * Update `beacon_sw/ablation.py`, `tables/tab_ablation.tex`, `TRACKER.md`, and `RESULTS_SUMMARY.md` once GPU numbers arrive (and fix outdated `5.90 GB / block=512` storage numbers in `TRACKER.md` & `RESULTS_SUMMARY.md` to match the verified `configs/beacon_sw/final.json`: `5.764 GB / 4.375 GB / 5.946 GB`).
3. **Poster Ownership (Right Column + Final Poster Assembly & Print Export):**
   * Own the **Pareto Frontier** (`fig_pareto_sw.pdf`), **5-Row Ablation Table** (`tab_ablation.tex`), and **Conclusions / Limitations / Adaptive Weight Decay Future Work** box.
   * Serve as **Poster Designer / Assembler** (set up the shared A0 template Day 1, enforce typography & color palette, export print-ready 300+ DPI PDF by Day 3 night).

---

## 2. CRITICAL Engineering Gap You Must Implement First

Read `beacon_sw/ablation.py` and `scripts/run_gpu_suite.py` carefully before touching GPU!

### What Exists Today vs. What Is Needed
* **Row 1 (Original BEACON):** Already logged in `data/qwen-2.5-7b__BOSESIR.json` (`6.995 GB`, SST-2 `92.75%`, GSM8K `72.00%`).
* **Row 5 (Final BEACON-SW):** Covered by Rohan's `qwen-2.5-7b` run using `configs/beacon_sw/final.json` (`5.764 GB`, `p=3, c=7, rho=0.45, 128/fp16, core=0, SW=Yes, noClip`).
* **Rows 2, 3, and 4 (MISSING GPU Runner Support!):**
  * Currently `scripts/run_gpu_suite.py::run_gpu_eval()` ONLY loads `configs/beacon_sw/final.json`—it does **not** yet have an `--ablation` mode to evaluate Rows 2, 3, and 4 from `beacon_sw/ablation.py::ABLATION_DEFINITIONS`!
  * Furthermore, in `beacon_sw/ablation.py::generate_ablation_tables()` (lines 210–221), Rows 2–4 currently output `"--"` (`Pending GPU Execution`) unconditionally—it only reads `live_metrics` for Row 5!

### Exact Task for Your AI Agent
Ask your agent to implement a clean **`--ablation-rows`** (or dedicated `scripts/run_ablation_gpu.py`) runner that:
1. Loads `Qwen/Qwen2.5-7B-Instruct` once cleanly on CUDA (`device_map="auto"`, no `max_memory` cap!), detects super weights (`top_k=6`), or **copies base weights cleanly / reloads model between rows** (`del model; gc.collect(); torch.cuda.empty_cache()` so quantization of Row 2 never leaks into Row 3!).
   * *Tip for Colab/Kaggle speed:* Instead of re-downloading weights, copy state dict or reload from HF local disk cache (`~10s` per row!) between Row 2, Row 3, and Row 4.
2. Evaluates `RealTaskEvaluator` (`evaluate_sst2` and `evaluate_gsm8k` from `scripts/run_gpu_suite.py`, e.g., `--eval-samples 50`) for:
   * **Row 2 (`Dissolve Core w/o SW`):** `p=2, c=7, rho=0.50, core=0, preserve_super_weights=False, outlier_clip=None, block=128/fp32` — **proves expected reasoning/accuracy collapse when core is dissolved without Super-Weight protection!**
   * **Row 3 (`Row 2 + SW Preservation`):** `p=2, c=7, rho=0.50, core=0, preserve_super_weights=True, outlier_clip=None, block=128/fp32` — **proves sparse FP16 Super Weights rescue accuracy!**
   * **Row 4 (`Row 3 + Clip + Block-512/FP16`):** Keep Row 4 (`p=2, c=7, block=512/fp16, clip=99.95`) as empirical confirmation on 7B of why coarse Block-512 + global percentile clipping fails without retraining, justifying Row 5's `block=128/fp16, p=3, c=7, rho=0.45, noClip`! *(Run Row 4 on `n=20` or `50` samples—verify with our `clip_outliers` 1M quantile subsampler already in `packer.py`).*
3. Saves measured `(sst2_acc, gsm8k_strict_acc)` per `row_id` into `results/beacon_sw/ablation_qwen25_7b.json` (in a `"measured_metrics"` dict on each row).
4. Updates `beacon_sw/ablation.py::generate_ablation_tables()` so Rows 2, 3, 4, and 5 automatically display measured numbers from `results/beacon_sw/ablation_qwen25_7b.json` & `results/beacon_sw/qwen-2.5-7b__BEACON_SW.json` instead of `"--"`, regenerating `tables/tab_ablation.tex`.

*(Keep `--dry-run` working and verify `PYTHONPATH=. pytest tests/` stays 8/8 passing!)*

---

## 3. Documentation Cleanup Tasks (Do Not Miss!)

Notice [`TRACKER.md`](../TRACKER.md) and [`RESULTS_SUMMARY.md`](../RESULTS_SUMMARY.md) currently contain **stale intermediate numbers** (`5.90 GB`, `block_size=512, rho=0.50`, and early simulated placeholders in lines 58–61 / 72–76 of `TRACKER.md`) from before commit `76f9089`.
Once the team's GPU JSON checkpoints are in:
* Update `TRACKER.md` & `RESULTS_SUMMARY.md` to reflect:
  * Frozen config: `p=3, c=7, rho=0.45, block_size=128, meta_dtype="fp16", core=0, top_k=6 SW, outlier_clip=null`
  * Verified storage: **Qwen `5.764 GB` (-17.4%)**, **Mistral `4.375 GB` (-25.8%)**, **Llama `5.946 GB` (-20.6%)**
  * Real measured GPU benchmark & ablation scores (zero placeholders!).

---

## 4. Poster Design & Assembly Checklist

* [ ] **Day 1:** Create shared 3-column A0 poster template (Overleaf `tikzposter`/`beamerposter`, Canva, or Figma) using team palette (`#0d9488` Teal highlight, `#a3195b` Crimson).
* [ ] **Day 2:** Reserve exact boxes for Rohan (Col 1), Rishabh (Col 2 Top), Hitansh (Col 2 Bottom), Swaraj (Col 3).
* [ ] **Day 3:** Drop in final vector PDFs (`fig_pareto_sw.pdf`, `fig_storage_breakdown.pdf`) + updated `tab_main.tex` / `tab_ablation.tex`. Run full readability check (fonts $\ge 24\text{pt}$ body) and export 300+ DPI print PDF.
* [ ] **Day 4:** Print/mount + lead final 3-minute relay pitch timing!
