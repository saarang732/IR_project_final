# Block 5: Packer & Exact Buffer Savings (Hitansh)

Drop-in content for `docs/swaraj/poster.tex` block 5. It replaces the two-line
`\slot{Hitansh (Day 2)}{...}` placeholder (delete it). The storage chart and savings table already in
block 5 stay as they are.

Figure: `fig_packer.pdf` (vector) / `fig_packer.png` (300 DPI), built by `make_fig_packer.py`.
The script recomputes every number below from `audit_packed_storage()` and the raw JSONs, and
asserts it before drawing:

```bash
PYTHONPATH=. python docs/hitansh/make_fig_packer.py
```

The figure is drawn for ~1:1 print at `0.95\linewidth` (smallest text 16 pt, titles 22 pt). It is
referenced as `../hitansh/fig_packer.pdf`, the same way block 3 references Naitik's figure, so it
does not need copying into `figures/`.

## Block text (LaTeX)

```latex
\begin{center}\includegraphics[width=0.95\linewidth]{../hitansh/fig_packer.pdf}\\
Shown for Llama-3.1-8B (5.946\,GB total; embeddings \& norms, 2.10\,GB, stored unchanged).
\end{center}
\textbf{Where the bytes go} (Qwen / Mistral / Llama, GB saved vs.\ original BEACON).
FP16 core: 0.93 / 1.31 / 1.31, as those layers are now quantised in the payload.
Metadata: 0.175 / 0.177 / 0.177 net, as scale + min take 4\,B per block instead of 8\,B.
Payload: 0.109 / 0.059 / 0.055 under the new allocation ($p{=}3$, $\rho{=}0.45$).
Super weights cost 48\,B: each slot gets the row mean before GPTQ, and the exact value is
written back on load. In the Qwen-only RTN ablation (block 7), dissolving the core did not
break the model and keeping super weights changed nothing measurable, so they are 48-byte
insurance (removing one collapses base Mistral-7B, block 3).
```

## Pitch line (replaces `POSTER_PLAN.md` line 87)

> "Our packer counts every byte. The 16-bit core, 0.93 to 1.31 GB of FP16 weights, disappears; those
> layers are now quantised like the rest. FP16 scales and mins cut metadata by a net 0.17 to 0.18 GB,
> and the six super weights cost just 48 bytes. Overall, storage falls 17.4% on Qwen, 26.2% on
> Mistral and 20.6% on Llama."

## Numbers (all asserted by `make_fig_packer.py`)

| Model | Original BEACON (4-task avg) | BEACON-SW (exact packed bytes) | Saved | FP16 core → 0 | Metadata saved (net) | Payload saved (net) |
|---|---|---|---|---|---|---|
| Qwen2.5-7B | 6.980 GB | 5.764 GB | −17.42% | 0.932 GB (2 layers) | 0.175 GB | 0.109 GB |
| Mistral-7B | 5.899 GB | 4.354 GB | −26.18% | 1.309 GB (3 layers) | 0.177 GB | 0.059 GB |
| Llama-3.1-8B | 7.486 GB | 5.946 GB | −20.58% | 1.309 GB (3 layers) | 0.177 GB | 0.055 GB |

- **Core and metadata savings** are identical on all four tasks, because they don't depend on the
  task's bit allocation.
- **Metadata is a net figure.** Original BEACON stores FP32 scale + min (8 B per 128-weight block)
  on the non-core layers; BEACON-SW stores FP16 (4 B) on all layers. For Llama, pure halving on the
  29 old layers would save 0.198 GB; the 3 former core layers add 0.020 GB of new blocks, giving
  0.177 GB.
- **Payload saved** is the residual of the total, not decomposed by cause. It covers the new
  allocation (p = 3, ρ = 0.45, attention ≥ 4 bits) and now also holds the former core layers. The
  core column is therefore gross; the net core saving is smaller.
- **Biases** are stored in FP16 and are the same in both methods: 258,048 B on Qwen (QKV biases);
  Mistral and Llama have none.
- **Super-weight dictionary:** 6 entries × 8 B (uint16 layer, row, col + fp16 value) = 48 B. The
  count of 6 is read from `configs/beacon_sw/super_weights.json` for every model (Mistral uses the
  `mistral-7b-instruct` entry). Included in every BEACON-SW total above.
- **Llama super weight** shown in the figure: `layers.1.mlp.down_proj` [788, 2427] = −0.605. It was
  measured by live hook detection and is recorded in `configs/beacon_sw/super_weights.json`.
- **Ablation (Qwen only, first 50 samples per task; Rows 2–3 use RTN, p = 2, ρ = 0.5, FP32
  metadata, as in the poster's ablation table). 1 question = 2 points:**
  - Row 2, core removed, no SW: SST-2 96, GSM8K 76, 6.358 GB (matched FP16: 100 / 74).
  - Row 3, with SW: 96 / 72, 48 B larger. The 4-point GSM8K gap is 2 questions, within noise.
  - Core removal was not ablated on Mistral or Llama.

## Q&A notes

- **"Did you write the packed file to disk?"** No. All packed sizes come from exact byte accounting
  in `audit_packed_storage()`: payload bits, block metadata, FP16 core, dictionary, biases, and
  native embeddings and norms. The weights themselves are quantised and dequantised in memory for
  evaluation.
- **"Why keep super weights if they don't change accuracy?"** On base Mistral-7B-v0.1, zeroing the
  one super weight sends perplexity from 6.42 to 4,301 (Naitik). The Instruct models we benchmark
  (including Mistral-7B-Instruct) barely move, but 48 bytes is a negligible price for that
  protection.
- **"How are the super weights kept out of quantisation?"** (GPTQ path, `packer.py:277`; the RTN path
  uses the block mean.)
  1. Each one is copied into the dictionary.
  2. Its slot is filled with the row mean, so it can't stretch its block's min/max.
  3. After dequantisation, the exact FP16 value is written back.
- **"Is removing the core safe on every model?"** We only ablated it on Qwen (RTN, 50 questions per
  task). The final Mistral and Llama runs have no core and stay within 8 points of matched FP16 on
  every task (largest gap: Mistral SST-2 88 vs 96; Llama's largest is GSM8K 70 vs 74), but that is
  the combined system, not an isolated test of the core.
- **Known chart issue (until Rohan's fix lands):** `fig_storage_breakdown` has two problems.
  - The Original bar uses only the GSM8K allocation (Qwen 6.995, Mistral 5.912, Llama 7.509 GB)
    instead of the 4-task average (6.980 / 5.899 / 7.486 GB).
  - The BEACON-SW bar re-solves the allocation instead of reading each run's actual allocation. That
    reproduces Qwen and Llama exactly, but shows Mistral at about 4.38 GB rather than the measured
    4.354 GB.
  - So the chart implies about −25.9% for Mistral and −20.8% for Llama. The table in block 5 has the
    correct values (−26.18%, −20.58%).
