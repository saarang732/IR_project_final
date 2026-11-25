# BEACON-SW Research Poster Blueprint & 4-Day Execution Plan

This document coordinates the **visual layout, narrative, colors, timeline, and 3-minute relay pitch** for our group poster presentation.

---

## 1. Poster Layout Blueprint (Recommended: 3-Column or 4-Zone A0 Landscape)

```text
+---------------------------------------------------------------------------------------------------+
|  BANNER: BEACON-SW — Pushing LLM Compression >=17-26% Beyond BEACON via Super-Weight Isolation    |
|  Team: Rohan, Hitansh, Rishabh, Swaraj, Naitik, Saarang  |  Key Stat: Strictly PTQ (Zero QAT)     |
+-------------------------------+-----------------------------------+-------------------------------+
| COLUMN 1 (ROHAN + NAITIK)     | COLUMN 2 (RISHABH + HITANSH)      | COLUMN 3 (SWARAJ + SAARANG)   |
|                               |                                   |                               |
| [1. Motivation & Bottlenecks] | [4. Method: Solver + GPTQ PTQ]    | [6. Pareto Frontier & Table]  |
|   (ROHAN)                     |   (RISHABH)                       |   (SAARANG)                   |
| - Orig BEACON loses ~1 GB to  | - Bose-Einstein solver (p=3 floor | - Fig: fig_pareto_sw.pdf      |
|   locked 16-bit core layers   |   eliminates 3-bit weakest links) |   (Teal stars hit <=40% FP16) |
| - 3-bit MLPs crash GSM8K      | - Sequential Block-128 GPTQ       | - Matched-harness FP16 check  |
|                               |   Hessian compensation            | - Condensed tab_main.tex      |
| [2. Engineering Diagnostic]   |                                   |                               |
|   (ROHAN)                     | [5. Packer & Buffer Savings]      | [7. 5-Row Ablation Proof]     |
| - Why Block-512 & 99.95%      |   (HITANSH)                       |   (SWARAJ)                    |
|   clipping failed (0% -> 98%) | - Dissolve 16-bit core safely     | - Table: tab_ablation.tex     |
|                               | - FP16 metadata (0.50->0.25 b/w)  |   (Core Collapse -> SW Rescue |
| [3. "1 Weight Breaks 7B!"     | - Sparse dict cost: ONLY 48 bytes |    -> Clip Pitfall -> Final)  |
|  & 3-Bit Layer Shift] (NAITIK)| - Fig: fig_storage_breakdown.pdf  |                               |
| - Mistral [1, 2070, 7310]     |   (-17.4% Qwen, -26.2% Mistral,   | [8. Takeaways & Future Work]  |
|   baseline vs gibberish box   |    -20.6% Llama)                  |   (SAARANG)                   |
| - 0 three-bit MLPs (p=2 -> 3) |                                   | - Adaptive Weight Decay (QAT) |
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

## 4. Original four-day schedule

The Mistral benchmark and poster copy are now complete. [Verified Mistral experiment](rishabh/EXPERIMENT.md)

| Day | Technical & GPU Checkpoints | Poster Creation Checkpoints |
|:---|:---|:---|
| **Day 1** | Everyone pulls `main` (`6eaeee8`).<br>• **Rohan:** Qwen2.5-7B 4 tasks DONE (`78.0% GSM8K / 98.0% SST-2 / 75.38 F1 / 22.92 ROUGE-L`); run ~5 min `--fp16-only`<br>• **Hitansh:** HF token + Llama-3.1-8B (`--compare-fp16` on Kaggle `T4 x2` / 24GB GPU)<br>• **Rishabh:** Mistral-7B (`--compare-fp16` on T4 / `T4 x2`)<br>• **Swaraj:** Run `--ablation --eval-samples 50`<br>• **Naitik:** CPU bit-shift forensics + GPU `verify_super_weight.py` on Mistral base/Instruct & Qwen<br>• **Saarang:** Clean `TRACKER.md` & `RESULTS_SUMMARY.md` stale numbers | **Swaraj** creates shared 3-column A0 poster template & shares link. **Saarang** drafts Conclusions / Adaptive Weight Decay box. |
| **Day 2** | Complete remaining tasks (`squad_v2`, `summarization`, Ablation Row 5, matched FP16). **Saarang** runs backup `--fp16-only`/tasks if anyone hits GPU quota. Push individual `.json` files by evening. | **Hitansh** creates the packer diagram; **Naitik** drops "1 Weight Breaks 7B" box + bit shift stat; **Rishabh** adds Solver+GPTQ box; **Rohan** adds Diagnostic (`0%/12% -> 98%`) table. |
| **Day 3** | **Rohan** merges all checkpoints, runs `beacon_sw/plot_results.py` & `scripts/make_all.py`. **Saarang** finishes final `TRACKER.md`/`RESULTS_SUMMARY.md` & runs full JSON-vs-poster numerical audit. | **Swaraj** places final high-res plots/tables into A0 poster. **Full team + Saarang proofread every number.** Export 300+ DPI print PDF by night. |
| **Day 4** | Repo frozen & `pytest tests/` passes (`12/12`). | Print/mount physical poster + **Saarang** leads 3 timed dry runs of the **6-person ~3.5-min relay pitch** + Q&A defense. |

---

## 5. 6-Person ~3.5-Minute Relay Pitch (~35 Seconds Per Person)

1. **Rohan (0:00–0:35 — Problem & Diagnostic Discovery):**
   > *"Standard BEACON leaves ~1 GB locked in a 16-bit core and drops MLPs to 3-bit, hurting GSM8K reasoning. Crucially, naively using Block-512 or percentile-99.95 clipping collapsed accuracy to 0–12%; switching to Block-128 with FP16 metadata and zero clipping restored baseline performance."*
2. **Naitik (0:35–1:10 — Super-Weight Forensics & 3-Bit Elimination):**
   > *"Why do early layers break if quantized without protection? Zeroing just ONE scalar coordinate in `mlp.down_proj` collapses Mistral-7B into gibberish [points to collapse box]. Isolating top-6 super weights in a forward pass and raising the solver floor from $p=2$ to $p=3$ eliminates all fragile 3-bit MLPs across every model."*
3. **Rishabh (1:10–1:45 — Bose–Einstein Allocation + GPTQ PTQ):**
   Use the verified Mistral Methods box and speaking notes. On 50 matched GSM8K examples, FP16 and BEACON-SW both scored 30%. [Rishabh’s poster copy](rishabh/EXPERIMENT.md#poster-methods-box)
4. **Hitansh (1:45–2:20 — Packer & Exact Buffer Savings):**
   > *"Extracting 6 scalars costs only 48 bytes in FP16 sparse storage, letting us dissolve the 1 GB FP16 core and halve metadata with FP16 scales/mins. Measuring exact packed buffer bytes—payloads, metadata, embeddings, norms—cuts storage by 17.4% on Qwen, 26.2% on Mistral, and 20.6% on Llama [points to stacked bars]."*
5. **Swaraj (2:20–2:55 — Causal Ablation Proof):**
   > *"Our 5-row Qwen ablation proves causality: dissolving the core without Super Weights collapses reasoning, adding our 48-byte sparse protection rescues it, Row 4 reproduces the Block-512 clip trap, and Row 5 with GPTQ hits `5.764 GB` while lifting Qwen GSM8K +6 pts over Original BEACON [points to `tab_ablation.tex`]."*
6. **Saarang (2:55–3:30 — Pareto Frontier & Future Work):**
   > *"Matched against identical FP16 prompts, BEACON-SW hits strict `< 40%` FP16 storage while staying near the 100% quality frontier [points to Teal Stars]. Finally, unlike training-time methods such as Apple's Adaptive Weight Decay, BEACON-SW runs 100% post-training—and combining both in future work could unlock Block-512 without collapse."*

---

## 6. Anticipated Judge Q&A (Prepped Answers)
* **Q: Did you compress weights by actually counting packed buffer bytes, or just theoretical bits?**
  * *A:* Exact packed bytes via `audit_packed_storage()`, counting packed weight nibbles/bytes, FP16 scales/mins, 8-byte/entry sparse dictionary, biases, and unquantized embeddings/norms—reproducing Original BEACON's logged baselines to 0 bytes error.
* **Q: Why Block-128 instead of Block-512?**
  * *A:* Without Hessian/QAT smoothing (like GPTQ/AWQ/Adaptive Weight Decay), sharing a single 4-bit min-max grid across 512 weights amplifies quantization error (`12%` SST-2 on Qwen2.5-0.5B). `Block-128 + FP16 metadata` cuts metadata by 50% while preserving exact `92%` baseline accuracy and still beating the `>= 15%` storage target. [Packed storage table](PROJECT_CONTEXT.md#verified-packed-storage)
* **Q: Where does Adaptive Weight Decay fit?**
  * *A:* Adaptive Weight Decay operates *during training* to suppress weight norms; BEACON-SW operates strictly *post-training* (`PTQ`) on frozen weights. Pairing them in future QAT work is a natural way to unlock coarser block sizes.
