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

## 2. Ablation Mode Is Already Built Into `scripts/run_gpu_suite.py`!

Read `beacon_sw/ablation.py` and `scripts/run_gpu_suite.py`:

### What Each Row Measures
* **Row 1 (Original BEACON):** Already logged in `data/qwen-2.5-7b__BOSESIR.json` (`6.995 GB`, SST-2 `92.75%`, GSM8K `72.00%`).
* **Row 2 (`Dissolve Core w/o SW`, RTN):** `p=2, c=7, rho=0.50, core=0, preserve_super_weights=False, block=128/fp32` — verifies collapse when core is dissolved without Super-Weight protection.
* **Row 3 (`Row 2 + SW Preservation`, RTN):** `p=2, c=7, rho=0.50, core=0, preserve_super_weights=True, block=128/fp32` — proves 48-byte sparse FP16 Super Weights rescue accuracy.
* **Row 4 (`Row 3 + Clip + Block-512/FP16`, RTN):** Proves why coarse `Block-512 + percentile 99.95` fails without retraining, justifying our pivot in Row 5.
* **Row 5 (`Final BEACON-SW`, GPTQ):** `p=3, c=7, rho=0.45, block=128/fp16, core=0, SW=Yes, noClip` with `SequentialGPTQQuantizer`.

### Exact Command to Execute the Ablation on GPU
`scripts/run_gpu_suite.py` already includes `--ablation` (and `beacon_sw/ablation.py::generate_ablation_tables()` reads `"measured_metrics"` directly from `results/beacon_sw/ablation_qwen25_7b.json`):

```bash
git pull origin main
python scripts/run_gpu_suite.py --device cuda --ablation --eval-samples 50
```
* It reloads cached `Qwen2.5-7B-Instruct` cleanly between rows (preserving `meta`/VRAM hygiene), evaluates SST-2 (logit scoring) & GSM8K (4-shot), checkpoints after every row into `results/beacon_sw/ablation_qwen25_7b.json`, and regenerates `tables/tab_ablation.tex` automatically!
* Note: Pass `--overwrite` if you need to re-run previously recorded rows.

*(Keep `--dry-run` working and verify `PYTHONPATH=. pytest tests/` stays 9/9 passing!)*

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
