# Track 2: Hitansh — Packer Engineering & `Llama-3.1-8B-Instruct` Benchmark

**First:** Read [`docs/PROJECT_CONTEXT.md`](./PROJECT_CONTEXT.md) and [`docs/POSTER_PLAN.md`](./POSTER_PLAN.md).
**Your Dedicated Notebook:** [`notebooks/hitansh_llama_3_1_8b.ipynb`](../notebooks/hitansh_llama_3_1_8b.ipynb) (built for Kaggle `T4 x2` & Google Colab + HF Secrets login).

## Prompt to Copy-Paste Into Your AI Agent
> *"Read `docs/PROJECT_CONTEXT.md`, `docs/POSTER_PLAN.md`, and `docs/HITANSH.md`. Strictly follow PTQ-only and zero-fabrication rules, help me run `llama-3_1-8b` across all 4 tasks with `--compare-fp16` on Kaggle `T4 x2`, verify Llama super weights, and commit ONLY my Llama JSONs."*

---

## 1. Your Scope & Ownership

1. **GPU Benchmarking:** Run the BEACON-SW evaluation suite on **`Llama-3.1-8B-Instruct`** (`llama-3_1-8b` $\rightarrow$ `meta-llama/Meta-Llama-3.1-8B-Instruct`) across `sst2`, `gsm8k`, `squad_v2`, and `summarization`.
2. **Super-Weight Coordinates Check:** Verify `configs/beacon_sw/super_weights.json` `"llama-3_1-8b"` entry against live single-forward-pass hook detection. **Done:** the entry now holds the 6 measured coordinates; primary is Layer 1 `mlp.down_proj` `[788, 2427]` = −0.605 (input spike ~43,698× median). The old placeholder coordinates (Layer 2 `[3968, 7003]`, Layer 1 `[2048, 5120]`) were not confirmed and are superseded.
3. **Poster Ownership (Center Column — Bottom + Packer Diagram):**
   * Explain **Core Dissolution + FP16 Metadata + Sparse Super-Weight Dictionary** (`beacon_sw/packer.py`).
   * Own the **Storage Buffer Breakdown Stacked Bar Chart** (`figures/fig_storage_breakdown.pdf`) and exact byte accounting narrative.

---

## 2. CRITICAL Hardware & Auth Warnings for Llama-3.1-8B

**DO NOT ignore these two constraints—they will save you hours:**

1. **Gated Repository (`HF_TOKEN` Required):**
   * `meta-llama/Meta-Llama-3.1-8B-Instruct` is gated on Hugging Face.
   * Ensure your HF account has accepted Meta's license at `huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct`, then set:
     ```bash
     export HF_TOKEN="hf_xxxxxxxxxxxxxxxxxxxx"
     ```
     (Or in Python/notebook: `from huggingface_hub import login; login(token=...)`).

2. **VRAM Math (Why a Single 15 GB Colab T4 May Struggle on 8B):**
   * `Llama-3.1-8B` has **8.03B parameters** $\rightarrow$ **`16.06 GB` (`14.96 GiB`) in unquantized FP16**.
   * A single free Colab Tesla T4 only has `14.56 GiB` VRAM, so ~0.5–1.0 GiB overflows to CPU!
   * **Best Free Solution: Use Kaggle `GPU T4 x2` Accelerator!**
     * Kaggle's `T4 x2` gives **30 GB total VRAM across 2 GPUs (`cuda:0` + `cuda:1`)**.
     * `scripts/run_gpu_suite.py` automatically uses `device_map="balanced"` on multi-GPU setups (`T4 x2`), splitting Llama-3.1-8B evenly (`~7.5 GB` per GPU) with **ZERO CPU offloading and `> 7 GB` free VRAM per GPU** for CUDA GPTQ!
   * *(Alternative: Any 24 GB GPU like RunPod RTX 3090/4090, Colab L4 24 GB, or A100 40 GB also fits 100% in VRAM).*
   * **Important check in `scripts/run_gpu_suite.py`:** Notice `RealTaskEvaluator` sends input tensors to `self.device` (`cuda:0`), and `SequentialGPTQQuantizer` copies each quantized tensor back to `module.weight.device` — this works seamlessly across multi-GPU `device_map="balanced"`.

---

## 3. Exact Commands to Execute

```bash
git pull origin main
export HF_TOKEN="hf_your_token_here"

# Step 1: Fast canary (SST-2 + GSM8K, 50 samples, with matched FP16 baseline)
python scripts/run_gpu_suite.py --device cuda --models llama-3_1-8b --tasks sst2 gsm8k --eval-samples 50 --compare-fp16

# Step 2: Complete remaining tasks (checkpoints auto-resume; --compare-fp16 records matched SQuAD/CNN/DM FP16)
python scripts/run_gpu_suite.py --device cuda --models llama-3_1-8b --tasks squad_v2 summarization --eval-samples 100 --compare-fp16

# Optional Step 3: Sanity-check super-weight detection & collapse on Llama
python scripts/verify_super_weight.py --model meta-llama/Meta-Llama-3.1-8B-Instruct --device cuda
```

## 4. Work Checklist
- [ ] Accept Llama-3.1-8B Meta license on HF and verify `HF_TOKEN` + `T4 x2` / 24GB VRAM.
- [ ] Run Canary (`sst2`, `gsm8k` 50 samples + `--compare-fp16`), confirm `llama-3_1-8b__BEACON_SW.json` saves cleanly.
- [ ] Run remaining tasks (`squad_v2`, `summarization` 100 samples + `--compare-fp16`) and verify `"fp16_matched"` has all 4 keys.
- [ ] Check live Llama super-weight coordinates vs `configs/beacon_sw/super_weights.json`.
- [ ] Design the **Packer Diagram** (`Core Dissolution + FP16 Meta + 48B SW Dict`) + narrative for `fig_storage_breakdown.pdf` on the poster.
- [ ] Commit only `results/beacon_sw/llama-3_1-8b__BEACON_SW.json`, `data/llama-3_1-8b__BEACON_SW.json`, and `llama-3_1-8b` entry in `configs/beacon_sw/super_weights.json`.

### Files You Should Commit (After Checking Results Look Sane)
* `results/beacon_sw/llama-3_1-8b__BEACON_SW.json`
* `data/llama-3_1-8b__BEACON_SW.json`
* (If new coordinates found) the `"llama-3_1-8b"` entry in `configs/beacon_sw/super_weights.json`.

---

## 4. Byte-Level Accounting Cheat Sheet (For Your Poster Section)

Why BEACON-SW saves **17.4%–26.2%** storage in `beacon_sw/packer.py` (audited breakdown in `docs/hitansh/POSTER_BOX.md`):
1. **Dissolving 16-bit Protected Core (`--protected-core-layers 0`):**
   * Original BEACON kept the first $\lceil 0.1 L \rceil$ layers in uncompressed FP16 (costing **`0.932 GB` on Qwen, `1.309 GB` on Mistral, `1.309 GB` on Llama**, identical on every task's allocation).
   * Those layers are now quantised with the rest. This is a gross figure: their quantised bytes move into the payload. Core removal was ablated on Qwen only (RTN, 50 samples/task); super weights are not what makes it possible.
2. **FP16 Block Metadata (`--block-size 128 --meta-dtype fp16`):**
   * Original BEACON stored per-block `scale` + `min` in FP32 (`8 bytes / 128 weights = 0.50 b/w`) on its non-core layers.
   * BEACON-SW stores them in FP16 (`4 bytes / 128 weights = 0.25 b/w`) on all layers. Net metadata saving: **0.175 GB on Qwen, 0.177 GB on Mistral and Llama** (less than a pure halving, because the former core layers add new blocks). Its accuracy effect was not isolated.
3. **Sparse Super-Weight Dictionary Footprint (`SparseSuperWeightDict`):**
   * Format: `uint16 layer (2B) + uint16 row (2B) + uint16 col (2B) + fp16 value (2B) = 8 bytes/entry`.
   * Protecting `top_k=6` super weights costs **48 bytes total**, negligible next to the 1.2–1.5 GB total saving.

### Llama-3.1-8B Target Metrics
* **Original BEACON:** `7.455–7.509 GB` | **Target:** $\le 6.35\text{ GB}$
* **BEACON-SW Measured Storage:** **`5.946 GB`** (`5.92 b/w`, **-20.58% saved**)
* **Baseline Reference:** FP16 (`M0`) GSM8K = `79.00%`, SST-2 = `94.38%` | Uniform INT4 (`M2`) GSM8K = `72.50%`, SST-2 = `92.62%` | Original BEACON GSM8K = `63.25%`, SST-2 = `91.88%`
