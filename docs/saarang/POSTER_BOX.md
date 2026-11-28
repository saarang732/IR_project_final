# Saarang (Track 6): Poster Blocks 6 & 8, Pitch Line, Q&A Card

Every number below comes from committed JSONs (audited in `results/beacon_sw/preprint_audit.md`):
`results/beacon_sw/{qwen-2.5-7b,mistral-7b,llama-3_1-8b}__BEACON_SW.json` (`beacon_sw` + `fp16_matched`),
`results/beacon_sw/layer_bit_forensics.json`, `results/beacon_sw/ablation_qwen25_7b.json`.

@Swaraj: paste each LaTeX snippet over my `\slot{...}` in `docs/swaraj/poster.tex` and delete the slot.
The block 6 table only uses matched-harness numbers, so it avoids the mixed-harness problem in `tab_main.tex`.

---

## Block 6: Pareto Frontier & Main Table (column 3)

Replace `\slot{Saarang (Day 2--3)}{Matched-harness FP16 check + condensed \texttt{tab\_main.tex}.}` with:

```latex
{\normalsize Each BEACON-SW score is compared with FP16 run on the \textbf{same prompts and samples}
(matched harness), so ``quality retained'' is apples-to-apples.}
\begin{center}
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}l l c c c c c c c@{}}
\toprule
Model & & GB & \%FP16 & SST-2 & GSM8K & SQuAD F1 & ROUGE-L & Retained \\
\midrule
\multirow{2}{*}{Qwen2.5-7B}   & FP16      & 15.23 & 100 & 100.0 & 74.0 & 74.05 & 22.58 & 100\% \\
                               & \cellcolor{beaconbg}\textbf{BEACON-SW} & \cellcolor{beaconbg}\textbf{5.764} & \cellcolor{beaconbg}\textbf{37.8} & \cellcolor{beaconbg}98.0 & \cellcolor{beaconbg}78.0 & \cellcolor{beaconbg}75.38 & \cellcolor{beaconbg}22.92 & \cellcolor{beaconbg}\textbf{101.7\%} \\
\midrule
\multirow{2}{*}{Mistral-7B}   & FP16      & 14.50 & 100 & 96.0  & 30.0 & 76.45 & 24.91 & 100\% \\
                               & \cellcolor{beaconbg}\textbf{BEACON-SW} & \cellcolor{beaconbg}\textbf{4.354} & \cellcolor{beaconbg}\textbf{30.0} & \cellcolor{beaconbg}88.0 & \cellcolor{beaconbg}30.0 & \cellcolor{beaconbg}73.34 & \cellcolor{beaconbg}25.73 & \cellcolor{beaconbg}\textbf{97.7\%} \\
\midrule
\multirow{2}{*}{Llama-3.1-8B} & FP16      & 16.06 & 100 & 98.0  & 74.0 & 87.67 & 24.31 & 100\% \\
                               & \cellcolor{beaconbg}\textbf{BEACON-SW} & \cellcolor{beaconbg}\textbf{5.946} & \cellcolor{beaconbg}\textbf{37.0} & \cellcolor{beaconbg}96.0 & \cellcolor{beaconbg}70.0 & \cellcolor{beaconbg}84.59 & \cellcolor{beaconbg}22.41 & \cellcolor{beaconbg}\textbf{95.3\%} \\
\bottomrule
\end{tabular}}
\end{center}
{\normalsize Retained = mean of the four task ratios (BEACON-SW / matched FP16). Samples: SST-2 50, GSM8K 50,
SQuAD v2 100 (45 answerable), CNN/DM 100; on 50-sample tasks 1 question = 2 points.
Mistral-7B-Instruct scores 30\% on GSM8K in FP16 too: a model limit, not a quantization loss.}
```

Needs `\usepackage{multirow}` in the preamble (add it next to `booktabs`).

Source per cell: GB = per-task `weights_gb`; FP16 GB = `weights_fp16_equivalent_gb`; scores = `beacon_sw.<task>.task_metrics` and `fp16_matched`.

---

## Block 8: Takeaways & Future Work (bottom of column 2)

Replace the whole `\slot{Saarang (Day 1--2)}{Conclusions box. ...}` with:

```latex
\begin{itemize}
  \item \textbf{17--26\% smaller than BEACON} on all three models (5.764 / 4.354 / 5.946\,GB),
        i.e.\ \textbf{30--38\% of FP16}, with \textbf{95--102\%} of matched-FP16 quality.
  \item \textbf{No 16-bit core and no 3-bit MLPs}: the $p{=}3$ floor gives every layer at least 4 bits.
  \item \textbf{Block size matters most}: Block-128 is safe; Block-512 + clipping drops GSM8K to 0\%.
\end{itemize}
\textbf{\color{beaconteal}Limitations}
\begin{itemize}
  \item Small samples (50--100 per task): gaps of 2--4 points are within noise.
  \item Super-weight protection gave no measurable gain on the Instruct models; single-weight collapse
        is shown only on base Mistral-7B. We keep it as 48-byte insurance.
  \item The final config changes several settings at once (Row 5), so it shows the combined system.
\end{itemize}
\textbf{\color{beaconteal}Future work: Adaptive Weight Decay}
\begin{itemize}
  \item Apple's \emph{Adaptive Weight Decay} tunes $\ell_2$ decay \textbf{during training} to keep weight norms small.
        BEACON-SW is \textbf{100\% post-training}: we did not train or fine-tune any model.
  \item Next step: quantize a model pre-conditioned with Adaptive Weight Decay. Smaller weight tails could make
        coarser blocks (Block-512, 4$\times$ less metadata) safe without the collapse we measured.
\end{itemize}
```

---

## Pitch line (Saarang, 2:55-3:30, about 35 s)

> "Here is the bottom line. Against FP16 run on the exact same prompts, BEACON-SW keeps 95 to 102 percent of the quality [point at the teal stars] while using only 30 to 38 percent of FP16's storage, and it is 17 to 26 percent smaller than original BEACON. Two honest caveats: our test sets are small, so a 2 to 4 point gap is noise, and super-weight protection only mattered on the base Mistral model. Everything we did is post-training. Methods like Apple's Adaptive Weight Decay shape the weights during training instead, and combining the two could make the coarser Block-512 safe. Today, Block-512 with clipping drops GSM8K to zero."

---

## Q&A card (Saarang's questions)

**Q: Your Qwen GSM8K (78%) is lower than the INT4 number in the old BEACON table (86.5%). Did you get worse?**
A: Those come from different test setups, so they can't be compared. On our harness, FP16 Qwen scores 74%, and BEACON-SW scores 78% on the same 50 questions.

**Q: How can quality retained be above 100%?**
A: On 50 questions, one question is 2 points. Qwen's 101.7% is within noise of FP16. We don't claim compression improves the model.

**Q: Why is Mistral's GSM8K only 30%?**
A: Mistral-7B-Instruct-v0.1 scores 30% in FP16 on the same questions. Compression lost nothing (30 vs 30).

**Q: If super weights didn't change accuracy, why keep them?**
A: On base Mistral-7B, zeroing one weight sends perplexity from 6.42 to 4,301. The Instruct models were robust, but protection costs only 48 bytes, so we keep it as insurance.

**Q: Did you use Adaptive Weight Decay?**
A: No. It is a training-time method and we did no training. BEACON-SW is strictly post-training quantization. We cite Adaptive Weight Decay as future work.

**Q: Is the storage real or estimated?**
A: Real. `audit_packed_storage()` counts every byte: packed weights, FP16 scales and mins, the 48-byte super-weight dictionary, biases, and unquantized embeddings and norms.

**Q: Your Mistral baselines are Instruct-v0.3 but BEACON-SW ran on v0.1. Isn't that unfair?**
A: Good catch, and we flag it. The two versions have identical transformer layers; only the vocabulary differs (32,000 vs 32,768 tokens, about 0.3% of the size). Our storage numbers are computed on the same tensor shapes for both sides, so the 26% saving is like for like. Our quality number compares v0.1 BEACON-SW against v0.1 FP16 on the same questions, so that is like for like too. What is not like for like is putting our Mistral row next to the other methods' v0.3 rows, and the bit allocation was taken from v0.3's logged layer energies rather than re-derived for v0.1.

**Q: Why only 50-100 samples per task?**
A: [Confirm the reason with Rohan before using this.] We had limited Kaggle GPU time for three 7-8B models, each with a matched FP16 run. We report sample counts on the poster and treat 2-4 point gaps as noise.

**Q: Which change actually helped most?**
A: The ablation shows block size is the critical one: Block-512 plus clipping collapses the model. The final row changes several settings together, so we present it as the combined system, not one cause.
