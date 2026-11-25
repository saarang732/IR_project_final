# Track 3: Rishabh — Super-Weight Verification & `Mistral-7B` Benchmark

**First:** Read [`docs/PROJECT_CONTEXT.md`](./PROJECT_CONTEXT.md) and [`docs/POSTER_PLAN.md`](./POSTER_PLAN.md).

---

## 1. Your Scope & Ownership

1. **Mandatory Super-Weight Collapse Verification (`Mistral-7B`):**
   * Run `scripts/verify_super_weight.py` on **`Mistral-7B`** to confirm single-forward-pass hook detection near **Layer 1, coordinate `[2070, 7310]`** in `mlp.down_proj`, and capture an exact **"Baseline vs. Zeroed-Out Collapse"** text generation output for the poster!
2. **GPU Benchmarking:** Run `scripts/run_gpu_suite.py` on **`mistral-7b`** (`mistralai/Mistral-7B-Instruct-v0.1`) across `sst2`, `gsm8k`, `squad_v2`, and `summarization`.
3. **Poster Ownership (Center Column — Method Theory & Collapse Visual Box):**
   * Explain **Bose–Einstein Layer Capacity Allocation (`bose_solve` with floor $p=3$)** + **Yu et al. Super-Weight Detection**.
   * Design the eye-catching **"1 Weight Breaks a 7B Model"** callout box showing the live Mistral generation before & after zeroing `[1, 2070, 7310]`.

---

## 2. Exact Commands to Execute

*(Note: `Mistral-7B` is 7.24B parameters $\approx 14.48\text{ GB}$ in FP16, so it fits cleanly on a free 15 GB Colab T4 or Kaggle T4/P100 as long as VRAM is empty at start).*

### Step A — Verify Super-Weight Detection & Capture Collapse Example
Note the difference between base and instruct versions:
* `configs/beacon_sw/super_weights.json` lists the Yu et al. reference coordinate `[1, 2070, 7310]` specifically for **`mistralai/Mistral-7B-v0.1`**.
* First run verification on `Mistral-7B-v0.1`, AND also check `Mistral-7B-Instruct-v0.1` (which `run_gpu_suite.py` evaluates) to confirm whether Instruct shares `[2070, 7310]` or has a nearby coordinate:
```bash
git pull origin main

# 1. Verify Yu et al. reference coordinate [1, 2070, 7310] & capture collapse snippet
python scripts/verify_super_weight.py --model mistralai/Mistral-7B-v0.1 --device cuda

# 2. (After restarting session / clearing VRAM) Verify Instruct model coordinates
python scripts/verify_super_weight.py --model mistralai/Mistral-7B-Instruct-v0.1 --device cuda
```
**Important for your Poster:** Save the exact terminal output showing:
* `Rank 1: Layer 1 [row, col] in model.layers.1.mlp.down_proj, spike score: ...`
* `[Baseline Generation]: "..."`
* `[Collapsed Generation]: "..."` (complete gibberish / repetition after zeroing ONLY 1 weight!)

### Step B — Run BEACON-SW Benchmark on Mistral-7B
*(Restart runtime or flush VRAM after Step A before running Step B!)*
```bash
# Canary first (SST-2 + GSM8K, 50 samples):
python scripts/run_gpu_suite.py --device cuda --models mistral-7b --tasks sst2 gsm8k --eval-samples 50

# Full 4-task suite (auto-resumes finished tasks):
python scripts/run_gpu_suite.py --device cuda --models mistral-7b --tasks sst2 squad_v2 gsm8k summarization --eval-samples 100
```

### Files You Should Commit
* `results/beacon_sw/mistral-7b__BEACON_SW.json`
* `data/mistral-7b__BEACON_SW.json`
* (If Instruct detection reveals distinct secondary super weights worth logging) update `"mistral-7b"` in `configs/beacon_sw/super_weights.json`.

---

## 3. Target & Baseline Reference Metrics (`mistral-7b`)

From `data/mistral-7b__*.json`:
* **Original BEACON (`BOSESIR`):** `5.885–5.912 GB` (`6.51 b/w`) | **Target:** $\le 5.00\text{ GB}$
* **BEACON-SW Measured Storage:** **`4.375 GB`** (`4.83 b/w`, **-25.84% saved** — massive storage win!)
* **Baseline Reference:**
  * FP16 (`M0`) GSM8K = `46.50%`, SST-2 = `95.12%`, SQuAD = `30.57`, CNN/DM = `21.36`
  * Uniform INT4 (`M2`) GSM8K = `46.50%`, SST-2 = `91.00%`, SQuAD = `22.40`, CNN/DM = `20.84`
  * Original BEACON GSM8K = `41.25%`, SST-2 = `91.62%`, SQuAD = `18.79`, CNN/DM = `20.89` (Original BEACON lost `-5.25` points on GSM8K due to 3-bit MLPs!)
  * **BEACON-SW Goal:** Recover GSM8K back toward `46.50%` and improve overall retention by raising Bose-Einstein floor from `p=2` (3-bit) to `p=3` (4-bit).

---

## 4. Technical Context for Your Poster Section (`beacon_sw/super_weight.py`)
* **How Detection Works (`SuperWeightDetector`):**
  1. Attaches forward hooks to every `*down_proj` linear layer.
  2. Runs a **single calibration forward pass** (`"The key insight behind transformer architectures is"`).
  3. Records channel-wise max $|X_{\text{in}}|$ and $|Y_{\text{out}}|$ over median:
     $$\text{spike\_score}(l) = \frac{\max |X_{\text{in}}^{(l)}|}{\operatorname{median}|X_{\text{in}}^{(l)}|} \times \frac{\max |Y_{\text{out}}^{(l)}|}{\operatorname{median}|Y_{\text{out}}^{(l)}|}$$
  4. Maps `(row = argmax |Y_out|, col = argmax |X_in|)` directly to the exact weight entry $W^{(l)}[\text{row}, \text{col}]$.
* **How Quantizer Handles It (`beacon_sw/packer.py`):**
  * Extracts $W[\text{row}, \text{col}]$ into `SparseSuperWeightDict` (`FP16`), temporarily replaces that scalar with its block mean so it doesn't stretch block min/max, quantizes the block, and restores the exact FP16 scalar afterward.
