# Track 5: Naitik — Super-Weight Collapse Forensics & Layer Bit-Allocation Analysis

**First:** Read [`docs/PROJECT_CONTEXT.md`](./PROJECT_CONTEXT.md) and [`docs/POSTER_PLAN.md`](./POSTER_PLAN.md).
**Your Dedicated Notebook:** [`notebooks/naitik_sw_forensics.ipynb`](../notebooks/naitik_sw_forensics.ipynb) (works on Kaggle `T4 x2` & Google Colab).

---

## Prompt to Copy-Paste Into Your AI Agent

> *"Read `docs/PROJECT_CONTEXT.md`, `docs/POSTER_PLAN.md`, and `docs/NAITIK.md`. Strictly follow PTQ-only and zero-fabrication rules, never overwrite `data/*__M0*`..`M3*` or `BOSESIR*` baselines, verify every file path and number directly from files or command output, and help me complete every item in my checklist."*

---

## 1. Your Scope & Technical Ownership

You own the **mechanistic proof** behind *why* BEACON-SW works cleanly after dissolving Original BEACON's expensive ~1 GB 16-bit core:

1. **Single-Scalar Collapse Verification (`scripts/verify_super_weight.py` on GPU):**
   * Run live forward-hook detection and single-weight zeroing collapse on:
     * **`mistralai/Mistral-7B-v0.1`** (confirm Yu et al. coordinate `[1, 2070, 7310]` in `mlp.down_proj`, capture exact **Baseline vs. Collapsed** text generation).
     * **`mistralai/Mistral-7B-Instruct-v0.1`** (check whether Instruct uses `[1, 2070, 7310]` or distinct coordinates).
     * **`Qwen/Qwen2.5-7B-Instruct`** (capture live perplexity/text collapse check for the verified top-6 coordinates already observed in Qwen hook detection).
   * Update `configs/beacon_sw/super_weights.json` (specifically replacing Qwen's old approximate placeholder `[1, 1536, 4864]` / `[2, 2048, 6144]` with the **measured top-6 hook coordinates**, and logging any new Mistral-Instruct coordinates without breaking `mistral-7b` reference entries!).
2. **Per-Layer Bit-Allocation Forensics (Local CPU — Zero GPU Needed!):**
   * Compare **Original BEACON (`BOSESIR`, $p_{\text{floor}}=2$)** vs. **BEACON-SW (`configs/beacon_sw/final.json`, $p_{\text{floor}}=3$)** across all three models using `data/*__BOSESIR__audit.json` and `beacon_sw/packer.py::audit_packed_storage`.
   * Quantify and export exact per-model **3-bit layer counts eliminated**, **protected 16-bit core bytes dissolved**, and **mean MLP/Attention bit-widths** so Hitansh, Swaraj, and you have rock-solid numbers for the poster.
3. **Poster Section Owned (Col 1 Middle / Col 2 Callout):**
   * **"1 Scalar Breaks a 7B Model!"** visual box (showing real `Mistral-7B` generation before and after zeroing `[1, 2070, 7310]` + Qwen live top-6 spike scores).
   * **Bit-Histogram Callout:** Showing how raising $p_{\text{floor}}=2 \to 3$ eliminates fragile 3-bit MLPs that ruined Original BEACON's GSM8K score.

---

## 2. Verified Ground-Truth Context You Need

* **Why `mlp.down_proj` hooks work (`beacon_sw/super_weight.py`):**
  * `SuperWeightDetector` runs a **single calibration forward pass** and measures for each `down_proj`:
    $$\text{spike\_score}(l) = \frac{\max |X_{\text{in}}^{(l)}|}{\operatorname{median}|X_{\text{in}}^{(l)}|} \times \frac{\max |Y_{\text{out}}^{(l)}|}{\operatorname{median}|Y_{\text{out}}^{(l)}|}$$
  * Maps `(row = argmax |Y_out|, col = argmax |X_in|)` directly to the single weight entry $W^{(l)}[\text{row}, \text{col}]$.
* **Observed Live `Qwen2.5-7B-Instruct` Hook Coordinates (Already Verified on Kaggle `T4 x2`):**
  * Layer `26` `[458, 5891]` (`spike_score: 6,629,498.88`, weight `0.796875`)
  * Layer `3` `[458, 16645]` (`spike_score: 5,091,511.78`, weight `-0.60546875`)
  * Layer `4` `[458, 13448]` (`spike_score: 1,796,992.57`, weight `-0.6640625`)
  * Layer `11` `[2570, 3676]` (`spike_score: 301,935.08`, weight `0.6328125`)
  * Layer `27` `[46, 16992]` (`spike_score: 181,953.36`, weight `0.095703125`)
  * Layer `1` `[2570, 4614]` (`spike_score: 162,876.22`, weight `0.00970458984375`)
* **Strict Rule on `configs/beacon_sw/final.json`:** Do **NOT** run `python beacon_sw/counterfactuals.py` directly if it overwrites `final.json`; use read-only imports (`run_counterfactual_sweep()`, `select_top_candidates()`) or `scripts/dry_pack_audit.py`.

---

## 3. Exact Commands to Execute

### Part A — Local CPU Analysis & Unit Check (Run Immediately)
```bash
git pull origin main
PYTHONPATH=. pytest tests/
PYTHONPATH=. python scripts/dry_pack_audit.py
PYTHONPATH=. python scripts/verify_super_weight.py --synthetic
```
*(Optional helper script you own cleanly without touching shared files: write a read-only script `scripts/export_sw_forensics.py` that reads `data/*__BOSESIR__audit.json` + `configs/beacon_sw/final.json` via `solve_layer_bits` / `bose_solve` and prints exact Original vs. BEACON-SW 2/3/4/5/6/8-bit histograms into `results/beacon_sw/layer_bit_forensics.json`.)*

### Part B — Live GPU Super-Weight Collapse Checks (Colab T4 or Kaggle T4, ~5–10 min total!)
Restart runtime or call `torch.cuda.empty_cache()` between models so 14.5 GB FP16 weights load cleanly:
```bash
# 1. Mistral-7B Base (verify Yu et al. [1, 2070, 7310] & save exact Baseline vs Collapsed quote!)
python scripts/verify_super_weight.py --model mistralai/Mistral-7B-v0.1 --device cuda

# 2. Mistral-7B-Instruct-v0.1 (compare Instruct super-weight coordinates)
python scripts/verify_super_weight.py --model mistralai/Mistral-7B-Instruct-v0.1 --device cuda

# 3. Qwen2.5-7B-Instruct (verify top-6 collapse & restoration)
python scripts/verify_super_weight.py --model Qwen/Qwen2.5-7B-Instruct --device cuda
```
Save the exact printed terminal outputs (spike scores, baseline generation, collapsed gibberish generation, restored text) into `results/beacon_sw/sw_collapse_logs.md` for your poster box!

---

## 4. Work Checklist

- [ ] **Step 1 (Local CPU):** Pull `main`, run `pytest tests/` (`12/12`), `scripts/dry_pack_audit.py`, and `scripts/verify_super_weight.py --synthetic`.
- [ ] **Step 2 (Layer Bit Forensics):** Compute exact bit-width distribution shift (Original BEACON 3-bit counts vs. BEACON-SW 4–8 bit counts & dissolved core sizes) into `results/beacon_sw/layer_bit_forensics.json`.
- [ ] **Step 3 (GPU Collapse Capture):** Run `scripts/verify_super_weight.py` on `Mistral-7B-v0.1`, `Mistral-7B-Instruct-v0.1`, and `Qwen2.5-7B-Instruct`; log verified outputs in `results/beacon_sw/sw_collapse_logs.md`.
- [ ] **Step 4 (Config Update):** Update `configs/beacon_sw/super_weights.json` (`qwen-2.5-7b` verified top-6 coordinates, plus `mistral-7b` Instruct verification notes). Verify `pytest tests/` still passes afterward!
- [ ] **Step 5 (Poster Asset):** Draft the **"1 Weight Breaks a 7B Model!"** side-by-side text box + 3-bit elimination stat block with **Rishabh** & **Swaraj** by Day 2 evening.
- [ ] **Step 6 (Git Sync):** Commit **only** `configs/beacon_sw/super_weights.json`, `results/beacon_sw/sw_collapse_logs.md`, `results/beacon_sw/layer_bit_forensics.json`, and any read-only analysis script you created after confirming tests pass.
