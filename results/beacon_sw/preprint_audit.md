# BEACON-SW Pre-Print Audit (Saarang, Track 6)

**Audited commit:** `404f8e5` (main, after merging saarang, hitansh, naitik, rizsahay, swaraj)
**Date:** 2026-11-27
**Tests:** `PYTHONPATH=. pytest tests/` -> 12 passed
**Rule applied:** every number on the poster must trace to a committed JSON in `results/beacon_sw/` or `data/`.

**FINAL STATUS (2026-11-28): SIGNED OFF FOR PRINT.** Final poster `docs/swaraj/poster.pdf` at `9631bd6` checked; every printed number matches this file and the raw JSONs.

Earlier status (re-audit at `05c51eb` + `df670c7`, 2026-11-27): DATA, FIGURES AND TABLES SIGNED OFF. All 3 must-fix items resolved. 2 should-fix items remain open (Swaraj, items 5-6). Final poster PDF still to be checked once assembled.

---

## 1. Checks that PASS

### Raw JSON checkpoints
| Check | Qwen2.5-7B | Mistral-7B | Llama-3.1-8B |
|:---|:---:|:---:|:---:|
| All 4 tasks measured (sst2, gsm8k, squad_v2, summarization) | PASS | PASS | PASS |
| `fp16_matched` present for all 4 tasks | PASS | PASS | PASS |
| Per-task `weights_gb` = audited packed size | 5.764 PASS | 4.354 PASS | 5.946 PASS |
| `results/` and `data/` copies identical | PASS | PASS | PASS |
| Frozen config (p=3, c=7, rho=0.45, Block-128, FP16 meta, no clip) | PASS | PASS | PASS (N_F 100.8) |
| SW dictionary = 48 B (top-6) | PASS | PASS | PASS |

### Storage (vs Original BEACON four-task average, `layer_bit_forensics.json`)
| Model | Original | BEACON-SW | Saved | b/w |
|:---|:---:|:---:|:---:|:---:|
| Qwen2.5-7B | 6.980 GB | 5.764 GB | -17.42% | 6.05 |
| Mistral-7B | 5.899 GB | 4.354 GB | -26.18% | 4.81 |
| Llama-3.1-8B | 7.486 GB | 5.946 GB | -20.58% | 5.92 |

Byte breakdown (core / metadata / payload saved): Qwen 0.932 / 0.175 / 0.109 GB, Mistral 1.309 / 0.177 / 0.059 GB, Llama 1.309 / 0.177 / 0.055 GB. Sums match the totals.

### Accuracy retention vs matched FP16 (mean of 4 tasks)
Qwen **101.7%**, Mistral **97.7%**, Llama **95.3%**. Matches `tables/tab_main.tex` "retained" column and the Pareto plot logic (`get_sw_retention` uses `fp16_matched`).

### Ablation (`ablation_qwen25_7b.json`, `tab_ablation.tex`, `tab_ablation_poster.tex`)
All 5 rows match the JSON: 6.995 / 6.358 / 6.358 / 6.001 / 5.764 GB; SST-2 92.75 / 96 / 96 / 58 / 98; GSM8K 72 / 76 / 72 / 0 / 78. Row 5 equals the main Qwen run (98 / 78).

### Super-weight forensics (`layer_bit_forensics.json`, `sw_collapse_logs.md`)
- 3-bit MLP layers on GSM8K allocation: Qwen 18 -> 0, Mistral 19 -> 0, Llama 20 -> 0 (17-20 across all tasks). PASS
- Core removed: 0.93 / 1.31 / 1.31 GB. PASS
- Mistral-7B base L1 [2070, 7310]: PPL 6.42 -> 4,300.98 (670x), restored 6.42. Instruct: Mistral 8.74 -> 9.69, Qwen 7.24 -> 8.38. PASS

### Poster (`docs/swaraj/poster.tex`) numbers checked
Block 3 (collapse box, 3-bit tiles), block 5 storage table, block 7 ablation table + takeaways, and `docs/hitansh/POSTER_BOX.md` byte breakdown: all PASS.

### Docs
`TRACKER.md` and `RESULTS_SUMMARY.md` contain no unbacked metrics (old "85.75 vs 86.50" GSM8K, 5.90 GB, Block-512 numbers all removed).

---

## 2. MUST FIX before print (all RESOLVED in `05c51eb`)

Re-audit results:
1. **RESOLVED.** Storage chart now reads from `layer_bit_forensics.json`: 6.98 -> 5.76 GB (-17.4%), 5.90 -> 4.35 GB (-26.2%), 7.49 -> 5.95 GB (-20.6%). Matches the audited table.
2. **RESOLVED.** Stale `icd10` entry removed from both Qwen JSONs; top-level `weights_gb` = 5.764; `tab_main.tex` Qwen b/w = 6.05.
3. **RESOLVED.** `tab_main.tex` now has an *FP16 (matched)* row above each BEACON-SW row (values match `fp16_matched` for all 3 models) and a footnote that the FP16-BEACON rows use the earlier harness.

Original findings:

| # | Issue | Evidence | Owner | Fix |
|:---:|:---|:---|:---:|:---|
| 1 | **Storage chart shows wrong numbers.** Qwen 6.99 -> 5.76 (-17.6%), Mistral 5.91 -> **4.38 (-25.9%)**, Llama 7.51 -> 5.95 (-20.8%). Audited: -17.42% / **4.354 (-26.18%)** / -20.58%. | `plot_results.py` builds the Original bar from the GSM8K task only (not the 4-task average) and recomputes the BEACON-SW allocation with a simplified rule (`attn = max(4, mlp)`) instead of reading the measured storage. | Rohan | Read both bars from `results/beacon_sw/layer_bit_forensics.json` (`original_beacon_by_task` mean and `beacon_sw.storage`), regenerate `fig_storage_breakdown`. |
| 2 | **Qwen b/w in `tab_main.tex` is 6.08, should be 6.05.** | Table averages per-task `weights_gb` including a stale `icd10` entry (5.902 GB), giving 5.791 GB. Same cause as the top-level `weights_gb = 5.791` in the Qwen JSON. | Rohan | Remove the empty `icd10` entry from `results/` and `data/qwen-2.5-7b__BEACON_SW.json` and set top-level `weights_gb` to 5.764 (same fix Hitansh applied to Llama), then regenerate `tab_main.tex` and the Pareto plot. |
| 3 | **`tab_main.tex` mixes harnesses in the same column.** BEACON-SW rows use the new harness (2-shot answerable SQuAD, 4-shot GSM8K), the FP16/INT8/INT4/BEACON rows use the old logged harness. Example: Qwen SQuAD BEACON-SW 75.4 vs FP16 36.7. | This is the 205% artifact the matched FP16 runs were added to avoid. The "retained" column is correct; the raw score columns invite a wrong comparison. | Rohan / Swaraj | Either add the matched FP16 row per model (from `fp16_matched`) directly under BEACON-SW and footnote that rows above it use the earlier harness, or show only the "retained" column for BEACON-SW on the poster. |

---

## 3. SHOULD FIX

Re-audit: **4 RESOLVED** (Llama L1 [788, 2427] in `super_weight.py`, tests and `docs/HITANSH.md`; tests 12/12). **7 RESOLVED** (`dry_pack_audit.py` uses the frozen config with 6 SWs). **5 RESOLVED** in `8b7fa29` (every ablation row has `quant_method` logged/rtn/gptq; Row 2 and Row 5 descriptions corrected; metrics and storage unchanged). **6 RESOLVED** in `8b7fa29` (block 7 bullet is Qwen-only; Hitansh's block 5 pasted).

Original findings:

| # | Issue | Owner |
|:---:|:---|:---:|
| 4 | Old Llama coordinates still hard-coded: `beacon_sw/super_weight.py` lines 28-33 (L2 [3968, 7003], L1 [2048, 5120]), `tests/test_super_weight.py` line 132, `docs/HITANSH.md` line 14. Measured: L1 [788, 2427]. Tests still pass because they assert the old value. | Rohan (code/tests), Hitansh (doc) |
| 5 | Ablation JSON descriptions stale: Row 2 says "(expected collapse)", Row 5 does not mention GPTQ; no `quant_method` field (RTN vs GPTQ only stated in `ablation.py` comments). | Swaraj |
| 6 | Poster block 7, "No core needed" bullet: soften to "Removing the core did not break Qwen2.5-7B" (ablation is Qwen only). Block 5 slot still a placeholder; paste from `docs/hitansh/POSTER_BOX.md`. | Swaraj |
| 7 | `scripts/dry_pack_audit.py` still uses Block-512 + 2 SW; its "Qwen FAILED 14.71%" output must not be quoted. | Rohan |

---

## 3b. Poster PDF check (`docs/swaraj/poster.pdf`, branch `swaraj`, `8b7fa29`)

Every number printed on the poster was checked against this file and the raw JSONs.

**PASS:** title (17-26%), block 3 (6.42 -> 4,300.98, 670x; Instruct 8.74 -> 9.69 and 7.24 -> 8.38; 3-bit tiles 18/19/20 -> 0; core 0.93/1.31/1.31 GB), block 5 (packer figure, byte breakdown 0.175/0.177/0.177 and 0.109/0.059/0.055 GB, storage chart 6.98 -> 5.76 / 5.90 -> 4.35 / 7.49 -> 5.95 GB), block 6 matched table (all 24 cells), block 7 ablation table and takeaways, block 8. No "SW rescue", "+6 pts", or unqualified "Mistral collapses" wording anywhere.

**NEW MUST FIX**

| # | Issue | Owner | Fix |
|:---:|:---|:---:|:---|
| 8 | **BEACON-SW stars are missing from the Pareto plot** (`figures/fig_pareto_sw.pdf` and the poster). The headline result is not on the headline figure. | Rohan | `scripts/common.py::gb_mean` averages `weights_gb` over all 5 `TASKS` including `icd10`. After the `icd10` cleanup, BEACON-SW has no `icd10` entry, so the mean is NaN, `storage_pct` is NaN and matplotlib silently drops the point. Change `np.mean` to `np.nanmean` in `gb_mean` (M0-M3/BEACON unaffected, they all have `icd10`), regenerate the figure, and check the stars land at about (37.8%, 101.7%) Qwen, (30.0%, 97.7%) Mistral, (37.0%, 95.3%) Llama. |

**SHOULD FIX**

| # | Issue | Owner |
|:---:|:---|:---:|
| 9 | Storage chart legend covers the Llama "7.49G" label. | Rohan |
| 10 | Blocks 1, 2 (Rohan) and 4 (Rishabh) are still placeholders. Re-check their numbers once filled. | Rohan, Rishabh |

## 3c. Re-check at `b8d59fb` (main) + PR #2 (`5486248`), 2026-11-27

- **8 RESOLVED.** `gb_mean` now skips missing tasks. Regenerated `fig_pareto_sw.pdf` shows the BEACON-SW stars at about (37.8%, 101.7%) Qwen, (30.0%, 97.7%) Mistral, (37.0%, 95.3%) Llama.
- **9 RESOLVED.** Storage chart legend moved above the plot; "7.49G" is readable. Bar values unchanged.
- **Block 4 (Rishabh, PR #2): PASS.** 4-6 bits per Mistral layer (`proj_bit_histogram` 4:210, 6:14), Block-128 GPTQ, six FP16 super weights, 4.354 GB, -26.18%, GSM8K 30% = FP16 on 50 examples. PR touches only `docs/rishabh/`; safe to merge.
- **Blocks 1-2 (Rohan, `docs/rohan/POSTER_BOX.md`): 3 corrections needed before pasting.**

| # | Issue | Fix |
|:---:|:---|:---|
| 11 | Block 1 says Original BEACON allocates "2--8 bits per layer". With floor p=2, `QUANTA_TO_BITS[2] = 3`, so the minimum is 3 bits (plus the 16-bit core). | "3--8 bits per layer (plus a 16-bit core)". |
| 12 | Block 2's Qwen2.5-0.5B table (PPL 48.40 / 53.30 / 72.74 / 54.28; SST-2 90 / 92 / 0 / 12 / 92) has no committed log or JSON; its only source is `docs/PROJECT_CONTEXT.md` §4.1. | Commit the original run log/JSON if available. Otherwise add a caption line: "Earlier local runs on Qwen2.5-0.5B (50 SST-2 samples); reported in PROJECT\_CONTEXT.md, raw log not committed." |
| 13 | Block 2's last sentence says the fix "recovers full accuracy on 7B--8B". Measured retention is 95.3-101.7% of matched FP16. | "keeps 95--102\% of matched-FP16 quality on 7B--8B". |

**Re-check at `fa8e7c3`: 11, 12, 13 RESOLVED.** Block 1 now says 3--8 bits (plus a 16-bit core); block 2 table carries the caption "Earlier local runs; raw log not committed"; block 2 last line says 95--102\% of matched-FP16 quality. PR #2 merged (`1c973dd`).

## 3d. Final poster check (`docs/swaraj/poster.pdf`, `9631bd6`, A0 landscape, 1 page, all fonts embedded)

Swaraj's A0 redesign (formatting only) re-checked block by block against the raw JSONs:

| Block | Checked | Result |
|:---|:---|:---:|
| Banner | 17-26% smaller, 30-38% of FP16, 95-102% matched-FP16 quality, 100% PTQ | PASS |
| 1 Motivation (Rohan) | 3-8 bits + 16-bit core; 0.93 / 1.31 / 1.31 GB; 18-20 three-bit MLPs (GSM8K) | PASS |
| 2 Diagnostic (Rohan) | Qwen2.5-0.5B table matches PROJECT_CONTEXT 4.1, "raw log not committed" caption present; Fix box says 95-102% | PASS |
| 3 Forensics (Naitik) | 6.42 -> 4,300.98 (670x / 669.69x); Instruct 8.74 -> 9.69, 7.24 -> 8.38; 18/19/20 -> 0; two-panel layout | PASS |
| 4 Method (Rishabh) | 4-6 bits per Mistral layer; Block-128 GPTQ; 6 FP16 SWs; 4.354 GB, -26.18%; GSM8K 30% = FP16 | PASS |
| 5 Packer (Hitansh) | "Where the bytes go" table 0.93/1.31/1.31, 0.175/0.177/0.177, 0.109/0.059/0.055; 48 B; poster chart 6.98->5.76 (-17.4%), 5.90->4.35 (-26.2%), 7.49->5.95 (-20.6%), legend clear | PASS |
| 6 Pareto + table (Saarang) | Poster re-render shows BEACON-SW stars at ~(37.8, 101.7), (30.0, 97.7), (37.0, 95.3); all 24 table cells | PASS |
| 7 Ablation (Swaraj) | 5 rows GB / %Red / SST-2 / GSM8K; Row 1 earlier-harness note; takeaways Qwen-only | PASS |
| 8 Takeaways (Saarang) | Full-width strip, text unchanged | PASS |
| Wording | No "SW rescue", "+6 pts", "full accuracy", or unqualified Mistral collapse | PASS |

Note: the source line under Naitik's collapse chart was cropped for space; the source remains `results/beacon_sw/sw_top6_detection.json` and `sw_collapse_logs.md`.

**Re-check of `9864dde` (A0 portrait, 2026-11-28):** layout-only diff against `9631bd6` (page orientation, column widths, figure widths, chip font sizes; block 8 sub-panels stacked). No number or wording changed; one A0 page, all fonts embedded. Sign-off stands.

## 3e. Mistral version mismatch (raised 2026-11-28, verified)

- **Fact:** every logged Mistral baseline (`data/mistral-7b__M0..M3.json`, `__BOSESIR.json`) records `repo_id = mistralai/Mistral-7B-Instruct-v0.3`. The BEACON-SW Mistral run (`results/` and `data/mistral-7b__BEACON_SW.json`) records `mistralai/Mistral-7B-Instruct-v0.1`. Qwen and Llama use the same model on both sides (Llama's `Meta-Llama-3.1-8B-Instruct` vs `Llama-3.1-8B-Instruct` is the same Hugging Face repo under its old and new name).
- **Storage (4.354 GB, -26.18%) is a same-shape comparison.** `audit_packed_storage()` derives tensor shapes and embedding bytes from the logged v0.3 audit (`data/mistral-7b__M2__audit.json`), not from the loaded model. Both sides of -26.18% are therefore counted on v0.3 shapes (embeddings + norms = 537,403,904 B, i.e. the 32,768-token v0.3 vocabulary). The transformer layers are identical in v0.1 and v0.3; only the vocabulary differs (32,000 vs 32,768 tokens), about 12.6 MB or 0.3% of the total.
- **Bit allocation came from v0.3.** `run_gpu_suite.py::solve_layer_bits` uses the logged v0.3 BEACON layer energies, so the v0.1 run was quantized with an allocation computed on v0.3. It still ran because the layer shapes match, but the allocation was not re-derived for v0.1.
- **Accuracy retention (97.7%) is valid.** BEACON-SW and its matched FP16 baseline are both v0.1, same prompts and samples.
- **Not directly comparable:** Mistral BEACON-SW (v0.1) against the FP16 / INT8 / INT4 / Fermi-Dirac / Original BEACON rows (v0.3) in `tab_main.tex` and the Pareto plot. Each retention is relative to its own version's FP16, but the methods were run on different checkpoints.
- **Action:** state this in Q&A (see `docs/saarang/POSTER_BOX.md`). Optional poster footnote under block 6, team decision since the poster is already signed off.

## 3f. Sample sizes (RESOLVED 2026-11-28)
Rohan confirmed: the 50 / 50 / 100 / 100 sample counts were chosen because compute was limited (Kaggle T4 x2 quota). Safe to state to judges.

Original note:
The 50 / 50 / 100 / 100 sample counts are prescribed in the track docs (`docs/SAARANG.md`, notebooks), but no committed doc states *why*. "To fit the Kaggle GPU budget" is an inference from the quota warnings and per-model run times, not a recorded decision. Confirm with Rohan before saying it to judges.

## 4. Known limitations to state on the poster / in Q&A
- Sample sizes: SST-2 50, GSM8K 50, SQuAD v2 100 (45 answerable), CNN/DM 100. One question = 2 points on 50-sample tasks, so gaps of 2-4 points are within noise.
- Mistral-Instruct-v0.1 GSM8K is 30% for both FP16 and BEACON-SW: a property of the model on this harness, not a quantization loss.
- Mistral: BEACON-SW was run on Instruct-v0.1, the logged baselines on Instruct-v0.3 (same layers, different vocabulary). Storage is a same-shape comparison; retention is v0.1 vs v0.1; cross-method rows are not same-checkpoint (section 3e).
- Ablation Row 1 is the logged baseline from an earlier harness; Rows 2-5 are matched with each other, not with Row 1.
- Row 5 changes several settings at once (p=3, rho=0.45, FP16 meta, GPTQ): it shows the combined system, not one isolated cause.
- SW preservation made no measurable accuracy difference on the Instruct models; single-weight collapse is shown only on base Mistral-7B.
- Adaptive Weight Decay is cited as related/future work only. BEACON-SW is 100% PTQ.

---

## 5. Sign-off
- [x] Must-fix 1-3 resolved and re-audited (`05c51eb`, 2026-11-27)
- [x] Raw JSONs, `figures/`, `tables/tab_main.tex`, `tables/tab_ablation*.tex`, `TRACKER.md`, `RESULTS_SUMMARY.md` signed off
- [x] Should-fix 5-6 (Swaraj) resolved in `8b7fa29`
- [x] Poster PDF (`8b7fa29`) numbers checked: all printed numbers pass
- [x] Must-fix 8 (Pareto stars) and 9 (legend) resolved and re-checked (`b8d59fb`)
- [x] Block 4 text checked (PR #2)
- [x] Blocks 1-2 corrections 11-13 resolved (`fa8e7c3`)
- [x] Swaraj recompiled with blocks 1, 2, 4 and the regenerated figures (`9631bd6`); final PDF re-checked
- [x] **Final sign-off by Saarang (2026-11-28): cleared for print.**
