# Track 4: Swaraj — Component Ablation & Master Poster Design/Print Lead

**First:** Read [`docs/PROJECT_CONTEXT.md`](./PROJECT_CONTEXT.md) and [`docs/POSTER_PLAN.md`](./POSTER_PLAN.md).
**Your Dedicated Notebook:** [`notebooks/swaraj_ablation.ipynb`](../notebooks/swaraj_ablation.ipynb) (works on Kaggle `T4 x2` & Google Colab).

## Prompt to Copy-Paste Into Your AI Agent
> *"Read `docs/PROJECT_CONTEXT.md`, `docs/POSTER_PLAN.md`, and `docs/SWARAJ.md`. Strictly follow PTQ-only and zero-fabrication rules, help me execute `--ablation --eval-samples 50` on GPU, verify `tables/tab_ablation.tex`, and assemble the 6-person A0 poster."*

---

## 1. Your Scope & Ownership

1. **5-Row Component Ablation GPU Execution (`Qwen2.5-7B-Instruct` on `SST-2` + `GSM8K`):**
   * Quantify the causal contribution of each BEACON-SW design choice defined in `beacon_sw/ablation.py::ABLATION_DEFINITIONS`.
   * *(Note: `TRACKER.md` & `RESULTS_SUMMARY.md` documentation cleanup has been handed off to **Saarang (`docs/SAARANG.md`)** so you can focus 100% on finishing the GPU ablation and designing/assembling the poster!)*
2. **Poster Ownership (Right Column Ablation + Final A0 Design, Assembly & Print Export):**
   * Own the **5-Row Ablation Table** (`tables/tab_ablation.tex`) and its causal takeaway box.
   * Serve as **Master Poster Designer / Assembler** (set up the shared 6-person 3-column A0 template Day 1, coordinate slots for Rohan, Naitik, Rishabh, Hitansh, Swaraj, Saarang, and export the print-ready 300+ DPI PDF by Day 3 night).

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

*(Keep `--dry-run` working and verify `PYTHONPATH=. pytest tests/` stays **12/12** passing!)*

---

## 3. Master Checklist (Ablation + Poster Design)

* [ ] **Day 1 (GPU Ablation):** Pull `main`, run `python scripts/run_gpu_suite.py --device cuda --ablation --eval-samples 50` (Rows 2–4 take < 5 min RTN; Row 5 runs GPTQ ~43 min).
* [ ] **Day 1 (Template):** Create shared 3-column A0 poster template (Overleaf `tikzposter`/`beamerposter`, Canva, or Figma) using team palette (`#0d9488` Teal highlight, `#a3195b` Crimson) with clean slots for **all 6 teammates**.
* [ ] **Day 2:** Verify `results/beacon_sw/ablation_qwen25_7b.json` and `tables/tab_ablation.tex` look clean and commit both (plus any ablation formatting improvements).
* [ ] **Day 3:** Drop in final vector PDFs (`fig_pareto_sw.pdf`, `fig_storage_breakdown.pdf`) + updated `tab_main.tex` / `tab_ablation.tex` + Naitik's collapse box + Hitansh's packer diagram. Sync with **Saarang**'s pre-print numerical audit and export 300+ DPI print PDF.
* [ ] **Day 4:** Print/mount poster and join timed 6-person relay rehearsals!
