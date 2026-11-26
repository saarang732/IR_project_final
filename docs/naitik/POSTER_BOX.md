# Track 5 poster assets (Naitik): Section 3, "1 Weight vs. a 7B Model" and the 3-bit layer shift

Placement: **Column 1, bottom** (per `docs/POSTER_PLAN.md`). Every number below comes from a file in this repo. The provenance table at the end lists the source for each one. Colours match the poster palette: BEACON-SW teal `#0d9488` and Original BEACON crimson `#a3195b`.

Figures (300 DPI PNG and vector PDF, regenerate with `python scripts/plot_sw_forensics.py`):
- `docs/naitik/fig_sw_collapse.png` / `.pdf` shows the perplexity multiplier when one weight is zeroed.
- `docs/naitik/fig_bit_shift.png` / `.pdf` shows the MLP bit-width histograms for Original BEACON vs BEACON-SW.

---

## Box 3a: "One Scalar, One Model"

**Headline:** In Mistral-7B, zeroing **one** of its 7 billion weights multiplies perplexity by **670×**.

**Side-by-side panel (Mistral-7B-v0.1, greedy, 30 new tokens, prompt in bold):**

| Weight `L1 [2070, 7310]` intact (value −0.273) | Weight set to 0 (everything else untouched) |
|---|---|
| **The key insight behind transformer architectures is** that the self-attention mechanism can be used to model the relationships between different parts of a sequence. This is a powerful idea, and it has | **The key insight behind transformer architectures is** not.<br>answ. . . . .................. |
| Perplexity **6.42** | Perplexity **4,300.98** |

Restoring the single value returns perplexity to exactly **6.42**.

**Second line (the honest Instruct result, placed directly under the panel):**
> The same coordinate is the #1 activation spike in **Mistral-7B-Instruct** (spike score 4.8 × 10⁸), but zeroing it there only moves perplexity **8.74 → 9.69 (1.11×)**. In **Qwen2.5-7B-Instruct** the top spike (`L26 [458, 5891]`) gives **7.24 → 8.38 (1.16×)**. Even zeroing all six detected super weights stays mild (Mistral-Instruct 9.54, Qwen 8.30), and the text remains fluent.

**Takeaway caption:**
> Super weights are real and detectable in one forward pass. In base models they are load-bearing; instruction tuning makes the models far more tolerant. BEACON-SW keeps the top 6 in FP16 for **48 bytes** per model, so this protection is close to free whichever regime a model is in.

Figure: `fig_sw_collapse.png`.

**Small table (optional, if space allows): Qwen2.5-7B-Instruct, the six coordinates BEACON-SW preserves**

| # | Layer | [row, col] | FP16 value | Spike score |
|---|---|---|---|---|
| 1 | 26 | [458, 5891] | 0.797 | 6,629,499 |
| 2 | 3 | [458, 16645] | −0.605 | 5,091,512 |
| 3 | 4 | [458, 13448] | −0.664 | 1,796,993 |
| 4 | 11 | [2570, 3676] | 0.633 | 301,935 |
| 5 | 27 | [46, 16992] | 0.096 | 181,953 |
| 6 | 1 | [2570, 4614] | 0.0097 | 162,876 |

---

## Box 3b: Stat block, "No More 3-Bit Weak Links"

**Three big numbers (one tile per model):**

| | Qwen2.5-7B | Mistral-7B | Llama-3.1-8B |
|---|---|---|---|
| 3-bit MLP layers, Original BEACON → BEACON-SW | **18 → 0** | **19 → 0** | **20 → 0** |
| 16-bit core removed | **0.93 GB** (layers 0–1) | **1.31 GB** (layers 0–2) | **1.31 GB** (layers 0–2) |
| Total packed storage | 6.980 → **5.764 GB (−17.42%)** | 5.899 → **4.354 GB (−26.18%)** | 7.486 → **5.946 GB (−20.58%)** |

Caption:
> Raising the Bose–Einstein floor from p = 2 to p = 3 makes 4 bits the minimum for every MLP, so no layer drops to the 3-bit allocations that hurt GSM8K. Without a 16-bit core, the 0.9–1.3 GB it occupied goes back into the budget. Mean quantized MLP width still *falls* (Qwen 4.54 → 4.14 bits) because the old allocator spent its budget on 8-bit layers to make up for the 3-bit ones.

The 3-bit counts are for the GSM8K allocation. Across all four logged tasks Original BEACON had 17–18 (Qwen), 18–20 (Mistral) and 18–20 (Llama) 3-bit MLP layers. BEACON-SW has 0 for every model and task. Storage is exact packed bytes from `audit_packed_storage()` (Original BEACON averaged over the four tasks).

Figure: `fig_bit_shift.png`.

---

## Pitch slot (Naitik, 0:35–1:10, about 35 s)

> "Why can we throw away BEACON's protected 16-bit core? Because the damage is concentrated. In Mistral-7B, a single weight, layer 1, row 2070, column 7310, is so important that zeroing it multiplies perplexity 670 times and the model starts printing dots *[point to panel]*. We find these super weights with one forward pass and keep the top six in FP16, which costs 48 bytes. Interestingly, the instruction-tuned models we benchmark are much more tolerant, so that protection is cheap insurance rather than the whole story. The other half is the solver: raising its floor from p = 2 to p = 3 removes every 3-bit MLP layer, 18 to 20 per model, down to zero *[point to tiles]*, and freeing the core recovers up to 1.3 GB."

This replaces the draft line in `POSTER_PLAN.md` ("Zeroing just ONE scalar ... collapses Mistral-7B into gibberish"). That line was only true for the base model, and our benchmarks use Instruct.

## Q&A prep

- **"If Instruct models barely react, why preserve super weights?"** It costs 48 bytes, and the measurement above is weight *removal* in FP16, not quantization noise. Whether preservation changes accuracy *under quantization* is tested causally in Swaraj's ablation (rows with and without SW), so cite those rows rather than this box.
- **"Is the coordinate stable?"** Yes. `L1 [2070, 7310]` is rank 1 in both Mistral base and Instruct, and it matches Yu et al. Rishabh's two independent GPU runs found the identical six Mistral-Instruct coordinates, values and spike scores (`docs/rishabh/NAITIK_HANDOFF.md` on branch `rizsahay`).
- **"Why did zeroing all six hurt less than zeroing the top one (Qwen 8.30 vs 8.38)?"** These are single measurements on one short passage. Treat differences under about 0.1 PPL as noise; the claim is about orders of magnitude (670× vs ~1.1×).
- **"Perplexity on what?"** One fixed general-science passage (in `sw_top6_detection.json` → `_meta.ppl_text`), fp16, no sampling. It is a sanity probe, not a benchmark.

## Number provenance

| Claim | Source |
|---|---|
| PPL 6.42 / 4,300.98 / 8.74 / 9.69 / 7.24 / 8.38 / all-6 values, coordinates, spike scores | `results/beacon_sw/sw_top6_detection.json` |
| Mistral base collapsed text (top-1 zeroed) | `results/beacon_sw/sw_collapse_logs.md` (Step B, Mistral-7B-v0.1) |
| 3-bit counts, core GB, storage, mean MLP bits | `results/beacon_sw/layer_bit_forensics.json` (`scripts/export_sw_forensics.py`) |
| 48-byte sparse dictionary | `audit_packed_storage(..., preserved_super_weights_count=6)` → `super_weight_dict_bytes` |
