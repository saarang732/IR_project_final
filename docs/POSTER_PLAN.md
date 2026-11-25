# BEACON-SW Research Poster Blueprint & 4-Day Execution Plan

This document coordinates the **visual layout, narrative, colors, timeline, and 3-minute relay pitch** for our group poster presentation.

---

## 1. Poster Layout Blueprint (Recommended: 3-Column or 4-Zone A0 Landscape)

```text
+---------------------------------------------------------------------------------------------------+
|  BANNER: BEACON-SW — Pushing LLM Compression >=17-26% Beyond BEACON via Super-Weight Isolation    |
|  Team: Rohan, Hitansh, Rishabh, Swaraj     |     Key Stat: Strictly PTQ (Zero Training / LoRA)    |
+-------------------------------+-----------------------------------+-------------------------------+
| COLUMN 1 (ROHAN)              | COLUMN 2 (RISHABH + HITANSH)      | COLUMN 3 (SWARAJ + ALL)       |
|                               |                                   |                               |
| [1. Motivation & Bottlenecks] | [3. Method: Super-Weight + Solver]| [5. Quality vs. Storage]      |
| - Orig BEACON loses ~1 GB to  |   (RISHABH)                       | - Fig: fig_pareto_sw.pdf      |
|   locked 16-bit core layers   | - Bose-Einstein solver (p=3 floor |   (Teal stars hit <=40% FP16) |
| - 3-bit MLPs crash GSM8K      |   eliminates 3-bit weakest links) | - Condensed tab_main.tex      |
|                               | - 1-pass mlp.down_proj hook       |   (Qwen, Mistral, Llama vs    |
| [2. Engineering Diagnostic]   | - Callout: "1 Scalar Breaks 7B!"  |    Original BEACON & INT4)    |
| - Why Block-512 & 99.95%      |   (Mistral [1, 2070, 7310] demo)  |                               |
|   clipping failed (0% -> 92%) |                                   | [6. 5-Row Ablation & Proof]   |
| - Validated on Qwen2.5-0.5B   | [4. Packer & Buffer Savings]      | - Table: tab_ablation.tex     |
|   before scaling to 7B-8B     |   (HITANSH)                       |   (Core Collapse -> SW Rescue |
|                               | - Dissolve 16-bit core safely     |    -> Clip Pitfall -> Final)  |
| [References]                  | - FP16 metadata (0.50->0.25 b/w)  |                               |
| - BEACON (ACL), Super Weight  | - Sparse dict cost: ONLY 48 bytes | [7. Takeaways & Future Work]  |
|   (Apple), Adaptive Weight    | - Fig: fig_storage_breakdown.pdf  | - Adaptive Weight Decay (QAT) |
|   Decay (Apple, Future Work)  |   (-17.4% Qwen, -25.8% Mistral,   |   + AWQ/GPTQ for Block-512    |
|                               |    -20.6% Llama)                  |                               |
+-------------------------------+-----------------------------------+-------------------------------+
```

---

## 2. Visual Consistency & Ready-Made Repo Assets

Use these exact colors and assets so the poster looks cohesive:
* **Color Palette (matches `beacon_sw/plot_results.py`):**
  * **BEACON-SW Highlight (Teal):** `#0d9488` (light callout bg: `#f0fdfa`)
  * **Original BEACON (Crimson):** `#a3195b`
  * **Protected Core Overhead (Red):** `#d0453a`
  * **Metadata / Fermi-Dirac (Orange):** `#e07b39`
  * **Quantized Payload / INT4 (Navy):** `#3f6fa6`
* **Drop-in Figures (300 DPI PNG & Vector PDF):**
  * `figures/fig_pareto_sw.pdf` / `.png` — Quality Retained vs. Storage (% of FP16) across Qwen2.5-7B, Mistral-7B, Llama-3.1-8B.
  * `figures/fig_storage_breakdown.pdf` / `.png` — Stacked bytes breakdown isolating Core Savings + Metadata Savings + Payload.
* **Drop-in LaTeX Tables:**
  * `tables/tab_main.tex` — Multi-model benchmark comparison.
  * `tables/tab_ablation.tex` — 5-row Qwen2.5-7B component ablation.
* **Poster Tooling:** Overleaf (`beamerposter` / `tikzposter`), Figma, or Canva (export PDF at 300+ DPI). **Readability rule:** Body text $\ge 24\text{pt}$, Headers $\ge 42\text{pt}$, Title $\ge 72\text{pt}$ on A0 so everything reads easily from 4–6 ft away.

---

## 3. Adaptive Weight Decay Framing (Important Conceptual Clarification)

If evaluators ask about `https://machinelearning.apple.com/research/adaptive-weight`:
* **Do NOT claim we ran Adaptive Weight Decay training on 7B models.**
* **How to frame it accurately on the poster (Related / Future Work box):**
  * *Training-Time vs. PTQ Tradeoff:* Apple's **Adaptive Weight Decay** tunes $\ell_2$ decay dynamically against cross-entropy gradients *during training* to keep weight norms tight and improve robustness to pruning.
  * When training is out of budget (frozen 7B–8B checkpoints), **BEACON-SW achieves tight dynamic range strictly post-training (`PTQ`)** by isolating the extreme scalar outliers (*Super Weights*) into 48 sparse bytes.
  * **Future Work:** Pre-conditioning models with Adaptive Weight Decay (or pairing BEACON with AWQ/GPTQ) could suppress heavy weight tails enough to unlock `Block-512` (`0.0625 b/w` metadata) without accuracy collapse.

---

## 4. Synchronized 4-Day Schedule

| Day | Technical & GPU Checkpoints | Poster Creation Checkpoints |
|:---|:---|:---|
| **Day 1 (Today)** | Everyone pulls `main` (`76f9089`).<br>• **Rohan:** Qwen2.5-7B (`sst2`, `gsm8k`)<br>• **Hitansh:** HF token + Llama-3.1-8B (`sst2`, `gsm8k` on Kaggle T4x2 / 24GB GPU)<br>• **Rishabh:** Mistral-7B collapse sanity check + (`sst2`, `gsm8k`)<br>• **Swaraj:** Extend runner + run Ablation Rows 2 & 3 | **Swaraj** creates shared 3-column A0 poster template & shares link. Each member drops initial bullet copy into their poster section. |
| **Day 2** | Complete remaining tasks (`squad_v2`, `summarization`) + Ablation Row 4. Push individual `.json` files to GitHub by evening. | **Hitansh** creates the BEACON-SW packer diagram; **Rishabh** adds the Mistral collapse text box; **Rohan** adds diagnostic mini-table (`0% -> 92%`). |
| **Day 3** | **Rohan** merges all checkpoints, runs `beacon_sw/plot_results.py` & `scripts/make_all.py`. **Swaraj** syncs `TRACKER.md` & `RESULTS_SUMMARY.md`. | **Swaraj** places final high-res plots/tables into poster. **Full team proofreads every number** against JSONs. **Export & send to print by night / Day 4 AM.** |
| **Day 4** | Repo frozen & `pytest tests/` passes (`8/8`). | Print/mount physical poster + **run 3 timed dry runs** of the 3-minute relay pitch + Q&A defense practice. |

---

## 5. 3-Minute Relay Pitch (45 Seconds Per Person)

1. **Rohan (0:00–0:45 — Problem & Diagnostic Insight):**
   > *"Standard Bose-Einstein allocation (BEACON) leaves two inefficiencies: an expensive 16-bit core costing ~1 GB, and 3-bit MLPs that break GSM8K reasoning. Crucially, we discovered naively enlarging blocks to 512 or clipping 99.95% of outliers destroys accuracy (`0–12%`), whereas Block-128 with FP16 metadata and zero non-super-weight clipping preserves full accuracy."*
2. **Rishabh (0:45–1:30 — Why Super Weights Enable Core Dissolution):**
   > *"Why do early layers normally fail if quantized? Yu et al. showed LLMs rely on a handful of extreme 'Super Weights' in `mlp.down_proj`. Zeroing out just ONE scalar coordinate `[1, 2070, 7310]` collapses Mistral-7B into gibberish [points to collapse box]. We run a single calibration forward pass to isolate the top 6 super weights and set BEACON's solver floor to `p=3` (4-bit minimum)."*
3. **Hitansh (1:30–2:15 — Packer Architecture & Buffer Compression):**
   > *"Once those 6 scalars are extracted into a tiny 48-byte FP16 dictionary, we safely dissolve the entire 1 GB FP16 core and cut metadata storage in half using FP16 scales/mins. Measuring exact packed buffer bytes—including payloads, metadata, embeddings, and norms—we cut storage by **17.4% on Qwen**, **25.8% on Mistral**, and **20.6% on Llama** [points to stacked bar chart]."*
4. **Swaraj (2:15–3:00 — Ablation Proof & Pareto Frontier):**
   > *"Our 5-row ablation confirms causality: dissolving the core without Super Weights collapses reasoning, adding our 48-byte protection rescues it, and raising the floor to 4-bit eliminates the GSM8K drop [points to ablation table]. On the Pareto frontier [points to teal stars], BEACON-SW hits strict `< 40%` FP16 storage while retaining quality—all 100% PTQ with zero retraining."*

---

## 6. Anticipated Judge Q&A (Prepped Answers)
* **Q: Did you compress weights by actually counting packed buffer bytes, or just theoretical bits?**
  * *A:* Exact packed bytes via `audit_packed_storage()`, counting packed weight nibbles/bytes, FP16 scales/mins, 8-byte/entry sparse dictionary, biases, and unquantized embeddings/norms—reproducing Original BEACON's logged baselines to 0 bytes error.
* **Q: Why Block-128 instead of Block-512?**
  * *A:* Without Hessian/QAT smoothing (like GPTQ/AWQ/Adaptive Weight Decay), sharing a single 4-bit min-max grid across 512 weights amplifies quantization error (`12%` SST-2 on Qwen2.5-0.5B). `Block-128 + FP16 metadata` cuts metadata by 50% while preserving exact `92%` baseline accuracy and still beating the `>= 15%` storage target (`-17.4%` to `-25.8%`).
* **Q: Where does Adaptive Weight Decay fit?**
  * *A:* Adaptive Weight Decay operates *during training* to suppress weight norms; BEACON-SW operates strictly *post-training* (`PTQ`) on frozen weights. Pairing them in future QAT work is a natural way to unlock coarser block sizes.
