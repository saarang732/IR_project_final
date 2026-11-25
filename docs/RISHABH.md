# Track 3: Rishabh — Super-Weight Verification & `Mistral-7B` Benchmark

The four matched GPU comparisons are complete. The experiment write-up includes the measured results, poster copy and speaking notes. [Experiment summary](rishabh/EXPERIMENT.md) · [Naitik’s coordinate handoff](rishabh/NAITIK_HANDOFF.md)

**First:** Read [`docs/PROJECT_CONTEXT.md`](./PROJECT_CONTEXT.md) and [`docs/POSTER_PLAN.md`](./POSTER_PLAN.md).
**Your Dedicated Notebook:** [`notebooks/rishabh_mistral_7b.ipynb`](../notebooks/rishabh_mistral_7b.ipynb) (works on Kaggle `T4 x2` & Google Colab).

## Prompt to Copy-Paste Into Your AI Agent
> *"Read `docs/PROJECT_CONTEXT.md`, `docs/POSTER_PLAN.md`, and `docs/RISHABH.md`. Strictly follow PTQ-only and zero-fabrication rules, help me run `mistral-7b` across all 4 tasks with `--compare-fp16`, check GSM8K recovery, and commit ONLY my Mistral JSONs."*

---

## 1. Your Scope & Ownership

1. **GPU Benchmarking:** Run `scripts/run_gpu_suite.py` on **`mistral-7b`** (`mistralai/Mistral-7B-Instruct-v0.1`) across `sst2`, `gsm8k`, `squad_v2`, and `summarization` (with `--compare-fp16` for matched FP16 retention). *(Super-weight zero-out collapse forensics on `Mistral-7B-v0.1` has moved to **Naitik (`docs/NAITIK.md`)** so you can focus on Mistral-7B quantization benchmarks and the Method section!)*
2. **Super-Weight Check for `mistral-7b`:** Inspect your printed `Super Weights for mistral-7b` coordinates from `run_gpu_suite.py` and share with **Naitik**.
3. **Poster Ownership (Center Column Top — Allocation Solver + GPTQ Method Box):**
   * Explain **Bose–Einstein Layer Capacity Allocation (`bose_solve` with floor $p=3$)** + **Sequential Block-128 GPTQ Hessian Compensation** (`SequentialGPTQQuantizer`), and showcase the **26.18% packed-storage reduction** for Mistral-7B.

---

## 2. Exact Commands to Execute

*(Note: `Mistral-7B` is 7.24B parameters $\approx 14.48\text{ GB}$ in FP16 — fits on a free 15 GB T4 or even faster on Kaggle `T4 x2` with `balanced` sharding).*

```bash
git pull origin main

# Canary first (SST-2 + GSM8K, 50 samples, with matched FP16 baseline):
python scripts/run_gpu_suite.py --device cuda --models mistral-7b --tasks sst2 gsm8k --eval-samples 50 --compare-fp16

# Complete SQuAD v2 & Summarization (resumes cleanly without re-running finished tasks):
python scripts/run_gpu_suite.py --device cuda --models mistral-7b --tasks squad_v2 summarization --eval-samples 100 --compare-fp16
```

## Work Checklist
- [x] Run the Mistral-7B canary (`sst2`, `gsm8k` 50 samples + `--compare-fp16`).
- [x] Run the remaining Mistral tasks (`squad_v2`, `summarization` 100 samples + `--compare-fp16`) and confirm `"fp16_matched"` has all 4 keys.
- [x] Record six detected super weights and report GSM8K against matched FP16 and the historical BEACON reference.
- [x] Author the top-center poster box (**Bose–Einstein solver $p=3$ and sequential block-128 GPTQ PTQ**).
- [x] Commit the two Mistral benchmark JSONs.

### Files You Should Commit
* `results/beacon_sw/mistral-7b__BEACON_SW.json`
* `data/mistral-7b__BEACON_SW.json`
* (If Instruct detection reveals distinct secondary super weights worth logging) update `"mistral-7b"` in `configs/beacon_sw/super_weights.json`.

---

## 3. Target & Baseline Reference Metrics (`mistral-7b`)

From `data/mistral-7b__*.json`:
* **Original BEACON (`BOSESIR`):** `5.885–5.912 GB` (`6.51 b/w`) | **Target:** $\le 5.00\text{ GB}$
* **BEACON-SW packed storage:** **`4.354 GB`** (`4.81 b/w`), **26.18% less** than the four-task Original BEACON storage average. [Byte audit](rishabh/evidence/summary.json)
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
