# Track 1: Rohan — Lead Integration & `Qwen2.5-7B-Instruct` Benchmark

**First:** Read [`docs/PROJECT_CONTEXT.md`](./PROJECT_CONTEXT.md) and [`docs/POSTER_PLAN.md`](./POSTER_PLAN.md).

---

## 1. Your Scope & Ownership

1. **GPU Benchmarking:** Run the full BEACON-SW evaluation suite on **`Qwen2.5-7B-Instruct`** (`qwen-2.5-7b`) across all 4 tasks (`sst2`, `gsm8k`, `squad_v2`, `summarization`).
2. **Super-Weight Spike Capture:** Run `scripts/verify_super_weight.py` on Qwen2.5-7B to log live detected super-weight spike scores & collapse behavior.
3. **Final Repo Integration & Plot Generation:** Merge JSON checkpoints from Hitansh (`llama-3_1-8b`), Rishabh (`mistral-7b`), and Swaraj (`ablation_qwen25_7b.json`), regenerate final plots & `tab_main.tex`, and verify unit tests.
4. **Poster Column 1:** Author the **Banner / Motivation** + **"Diagnostic Discovery (Why 512 / Clipping Failed)"** section.

---

## 2. Exact Commands to Execute

### Step A — GPU Benchmark (`Qwen2.5-7B-Instruct` fits on 15 GB Colab/Kaggle T4!)
```bash
git pull origin main

# Check VRAM is clear (~14.4 GiB free on T4). Recommended order: fast SST-2 & GSM8K canary first (--overwrite replaces old RTN checkpoint):
python scripts/run_gpu_suite.py --device cuda --models qwen-2.5-7b --tasks sst2 gsm8k --eval-samples 50 --overwrite

# Once SST-2 & GSM8K checkpoint cleanly, run SQuAD v2 & Summarization (resumes automatically):
python scripts/run_gpu_suite.py --device cuda --models qwen-2.5-7b --tasks sst2 squad_v2 gsm8k summarization --eval-samples 100

# Calibrate apples-to-apples FP16 retention under the identical prompt harness (~4-5 min total, skips quantization):
python scripts/run_gpu_suite.py --device cuda --models qwen-2.5-7b --tasks sst2 gsm8k --eval-samples 50 --fp16-only
python scripts/run_gpu_suite.py --device cuda --models qwen-2.5-7b --tasks squad_v2 summarization --eval-samples 100 --fp16-only
```
*Note on SQuAD v2:* ~50% of SQuAD v2 validation samples are unanswerable and skipped by `evaluate_squad`, so passing `--eval-samples 100` evaluates ~50 answerable questions (good sample size without taking too long).

### Step B — Capture Live Super-Weight Spike Metrics on Qwen
```bash
python scripts/verify_super_weight.py --model Qwen/Qwen2.5-7B-Instruct --device cuda
```
Record the printed top-3 super-weight `(layer, row, col, spike_score)` values and update `configs/beacon_sw/super_weights.json` (only the `"qwen-2.5-7b"` block) if real hook detection reveals stronger coordinates than the reference placeholders.

### Step C — Final Merge & Asset Regeneration (Day 3)
Once `results/beacon_sw/` and `data/` contain all three `__BEACON_SW.json` files + `ablation_qwen25_7b.json`:
```bash
PYTHONPATH=. python beacon_sw/plot_results.py
PYTHONPATH=. python beacon_sw/ablation.py
cd scripts && python make_all.py && cd ..
PYTHONPATH=. pytest tests/
```
Verify generated files:
* `figures/fig_pareto_sw.pdf` & `.png` (all 3 model panels now show the **TEAL STAR**)
* `figures/fig_storage_breakdown.pdf` & `.png` (`5.76G (-17.4%)`, `4.38G (-25.8%)`, `5.95G (-20.6%)`)
* `tables/tab_main.tex` & `tables/tab_ablation.tex`

---

## 3. Target & Baseline Reference Metrics (`qwen-2.5-7b`)

From `data/qwen-2.5-7b__*.json`:
* **Original BEACON (`BOSESIR`):** `6.980–7.000 GB` (`7.33 b/w`) | Target: **$\le 5.95\text{ GB}$ (`>= 15%` saved)**
* **BEACON-SW Measured Storage:** **`5.764 GB`** (`6.05 b/w`, **-17.42% reduction** — **PASSES TARGET**)
* **Baseline Accuracy Targets (from `data/`):**
  * **FP16 (`M0`):** SST-2 `93.00%`, SQuAD `36.70 F1`, GSM8K `84.75%`, CNN/DM `17.59`
  * **Uniform INT4 (`M2`):** SST-2 `91.88%`, SQuAD `34.15 F1`, GSM8K `86.50%`, CNN/DM `17.95`
  * **Original BEACON (`BOSESIR`):** SST-2 `92.75%`, SQuAD `35.72 F1`, GSM8K `72.00%`, CNN/DM `17.19` (Target for BEACON-SW: close the GSM8K gap toward `86.50%` while matching/beating retention!)

---

## 4. Poster Content Checklist (Left Column)
* [ ] **Header / Problem Box:** 2 bottlenecks of Original BEACON (`0.93 GB` 16-bit core on Qwen; 3-bit MLPs dropping GSM8K from `86.5% -> 72.0%`).
* [ ] **Diagnostic Discovery Mini-Table:** Include the controlled `Qwen2.5-0.5B` finding proving why `percentile=99.95` (`0.0%`) and `block=512` (`12.0%`) failed and why `block=128 / fp16 / noClip / SW6` matches baseline (`92.0%`).
* [ ] **Canary Sanity Check Rule:** Verify Qwen2.5-7B GSM8K score does not drop `> 2` pts below Original BEACON before publishing final poster assets.
