# Track 6: Saarang — Docs Sync, Matched-FP16 Audit, Adaptive Weight Decay & Pitch/Q&A Lead

**First:** Read [`docs/PROJECT_CONTEXT.md`](./PROJECT_CONTEXT.md) and [`docs/POSTER_PLAN.md`](./POSTER_PLAN.md).
**Your Dedicated Notebook:** [`notebooks/saarang_audit_backup.ipynb`](../notebooks/saarang_audit_backup.ipynb) (works on Kaggle `T4 x2` & Google Colab).

---

## Prompt to Copy-Paste Into Your AI Agent

> *"Read `docs/PROJECT_CONTEXT.md`, `docs/POSTER_PLAN.md`, and `docs/SAARANG.md`. Never fabricate or interpolate metrics, never claim we trained models with Adaptive Weight Decay, check every figure/table value directly against raw `results/beacon_sw/*.json` and `data/*`, and help me complete every item in my checklist."*

---

## 1. Your Scope & Technical Ownership

You serve two high-impact roles across the 6-person team: **Truth/Audit Synchronization** and **Backup Compute + Poster Narrative Polish**:

1. **Repository Truth & Docs Cleanup (Zero Stale Numbers!):**
   * Update [`TRACKER.md`](../TRACKER.md) and [`RESULTS_SUMMARY.md`](../RESULTS_SUMMARY.md), which still contain outdated intermediate numbers (`5.90 GB`, `block_size=512`, `rho=0.50`, simulated placeholder notes).
   * Bring both files cleanly up to date with:
     * Frozen PTQ config (`configs/beacon_sw/final.json`): `p_floor=3, c_ceiling=7, rho=0.45, block_size=128, meta_dtype="fp16", protected_core_layers=0, preserve_super_weights=true, outlier_clip=null`, quantizer `SequentialGPTQQuantizer`.
     * Exact verified packed storage: Qwen **`5.764 GB`** (`-17.42%`), Mistral **`4.375 GB`** (`-25.84%`), Llama **`5.946 GB`** (`-20.58%`).
     * Live GPU benchmark + ablation metrics as teammates commit their JSONs.
2. **Pre-Print Numerical Audit & Matched-FP16 Verification:**
   * Audit every number plotted in `figures/fig_pareto_sw.pdf`, `figures/fig_storage_breakdown.pdf`, `tables/tab_main.tex`, `tables/tab_ablation.tex`, and the poster draft against the actual JSON checkpoints in `results/beacon_sw/` and `data/`.
   * Confirm every model (`qwen-2.5-7b`, `mistral-7b`, `llama-3_1-8b`) has matched-harness **`fp16_matched`** values recorded so Pareto **"Quality Retained (%)"** is strictly apples-to-apples (no cross-harness `205%` SQuAD artifacts!).
   * **Backup Kaggle GPU Runner:** If any teammate hits GPU quota limits before finishing `squad_v2`, `summarization`, `--fp16-only`, or `Ablation Row 5`, step in on your Kaggle `T4 x2` / Colab runtime to finish their remaining `--tasks` cleanly.
3. **Adaptive Weight Decay Framing + Conclusions / Limitations Box + Pitch Timing:**
   * Author the **Takeaways & Future Work** poster panel accurately framing **Apple's Adaptive Weight Decay** (`https://machinelearning.apple.com/research/adaptive-weight`): contrasting *training-time norm regularization* against *BEACON-SW strict Post-Training Quantization (`PTQ`)*.
   * Own **6-person relay pitch choreography** (30–40s per speaker, ~3.5 minutes total) and **Judge Q&A defense rehearsal**.

---

## 2. Critical Technical Context (Read Carefully!)

1. **Why `--fp16-only` / `--compare-fp16` Matters (`scripts/run_gpu_suite.py` & `beacon_sw/plot_results.py`):**
   * Original BEACON `data/*__M0.json` baselines evaluated raw zero-shot/all-questions SQuAD v2 (where `M0` F1 was `36.70` on Qwen, `30.57` on Mistral, `12.83` on Llama).
   * `RealTaskEvaluator` evaluates 2-shot extraction on **answerable** SQuAD v2 questions (where Qwen BEACON-SW scored **`75.38 F1`**). Dividing `75.38 / 36.70` artificially produced `205.4%` retention!
   * Commit `6eaeee8` fixed this via `--fp16-only` / `--compare-fp16`, saving `fp16_matched` inside `results/beacon_sw/<model>__BEACON_SW.json` so `beacon_sw/plot_results.py::get_sw_retention()` computes true apples-to-apples retention (`~95–99%`).
   * **Your Audit Check:** Verify all 3 `__BEACON_SW.json` files include non-empty `"fp16_matched"` for all 4 tasks before final print export!
2. **Current Measured Qwen2.5-7B Checkpoint (`50` Canary / `100` Eval Samples):**
   * Packed Storage: **`5.764 GB`** (`6.05 b/w`, `-17.42%` vs Original BEACON `6.980 GB`)
   * `sst2`: **`98.0%`** (50 samples) | `gsm8k`: **`78.0%`** (50 samples) | `squad_v2`: **`75.38 F1 | 60.00 EM`** (45 answerable) | `summarization`: **`22.92 ROUGE-L`** (100 samples).
   * Remaining on Qwen: `--fp16-only` calibration pass (~5 min on `T4 x2`).

---

## 3. Exact Commands You Will Run

### Verification & Pre-Print Consistency Audit (Local CPU)
```bash
git pull origin main
PYTHONPATH=. pytest tests/
PYTHONPATH=. python scripts/run_gpu_suite.py --dry-run
PYTHONPATH=. python beacon_sw/plot_results.py
PYTHONPATH=. python beacon_sw/ablation.py
```

### Backup GPU Commands (Only If Needed to Help Teammates Finish Fast)
```bash
# Finish matched FP16 baseline on any model whose checkpoint already exists (~5 min):
python scripts/run_gpu_suite.py --device cuda --models <model_key> --tasks sst2 gsm8k --eval-samples 50 --fp16-only
python scripts/run_gpu_suite.py --device cuda --models <model_key> --tasks squad_v2 summarization --eval-samples 100 --fp16-only
```

---

## 4. Work Checklist

- [ ] **Step 1 (Baseline Sync — Day 1):** Pull `main`, inspect [`TRACKER.md`](../TRACKER.md) and [`RESULTS_SUMMARY.md`](../RESULTS_SUMMARY.md), replace stale `block_size=512 / 5.90 GB / clip` numbers with `configs/beacon_sw/final.json` (`128 / fp16 / core=0 / SW6 / noClip`) and exact verified storage (`5.764 / 4.375 / 5.946 GB`). Mark unrun Mistral/Llama/Ablation metrics strictly as `Pending GPU` until committed.
- [ ] **Step 2 (Poster Content — Day 1–2):** Draft the **Conclusions / Limitations / Adaptive Weight Decay Future Work** box (`docs/POSTER_PLAN.md` Section 3) + refine the **6-person relay script & Judge Q&A card**.
- [ ] **Step 3 (GPU Support — Day 2):** Coordinate with **Hitansh**, **Rishabh**, **Swaraj**, and **Rohan**; run backup `--fp16-only` or remaining tasks on Kaggle `T4 x2` if anyone hits GPU limits.
- [ ] **Step 4 (Final Numerical Audit — Day 3):** After all JSONs land on `main`, audit every number in `TRACKER.md`, `RESULTS_SUMMARY.md`, `tables/tab_main.tex`, `tables/tab_ablation.tex`, and the poster PDF against raw JSONs (`results/beacon_sw/*.json`). Confirm `"fp16_matched"` is present on all 3 models. Save sign-off summary in `results/beacon_sw/preprint_audit.md`.
- [ ] **Step 5 (Rehearsal — Day 4):** Lead 3 timed dry runs of the 6-person relay pitch (~3.5 minutes) and grill teammates on Q&A defense (buffer byte accounting, Block-128 vs Block-512, SQuAD v2 `fp16_matched`, Adaptive Weight Decay scope).
- [ ] **Step 6 (Git Sync):** Commit only `TRACKER.md`, `RESULTS_SUMMARY.md`, and `results/beacon_sw/preprint_audit.md` (do not overwrite teammates' model JSONs unless backing up an agreed task).
