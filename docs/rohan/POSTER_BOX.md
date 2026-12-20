# Blocks 1 & 2: Motivation, Bottlenecks & Engineering Diagnostic (Rohan)

Drop-in content for `docs/swaraj/poster.tex` Blocks 1 and 2 (each sized to fit comfortably in ~10 cm of Column 1 height, replacing the `\slot{Rohan (Day 2)}{...}` placeholders).

---

## Block 1: Motivation & Bottlenecks (LaTeX)

```latex
\textbf{Original BEACON} allocates 3--8 bits per layer (plus a 16-bit core) via a shared-$\mu$ Bose--Einstein solver, but leaves two costly bottlenecks:
\begin{itemize}
  \item \textbf{Expensive 16-bit protected core:} Locking the first $\lceil 0.1L \rceil$ layers in FP16 consumes \textbf{0.93\,GB} on Qwen2.5-7B (2 layers) and \textbf{1.31\,GB} on Mistral-7B / Llama-3.1-8B (3 layers).
  \item \textbf{Fragile 3-bit MLPs:} Allowing floor $p{=}2$ leaves 18--20 MLP layers at 3 bits (GSM8K allocation), hurting multi-step reasoning.
\end{itemize}
\textbf{Goal:} Cut packed buffer storage $\ge$15\% below Original BEACON strictly post-training (\textbf{100\% PTQ}, zero retraining) while retaining FP16 accuracy.
```

---

## Block 2: Engineering Diagnostic (LaTeX)

```latex
Before scaling to 7B--8B, controlled ablations on \textbf{Qwen2.5-0.5B-Instruct} (50 SST-2 samples; 512-tok PPL) exposed why naive extra compression fails:
\begin{center}
\begin{tabular}{@{}lcc@{}}
\toprule
Configuration (Qwen2.5-0.5B) & PPL $\downarrow$ & SST-2 (\%) \\
\midrule
FP16 Baseline & 48.40 & 90.0 \\
Orig.\ BEACON (128 / FP32 / core=2 / no clip) & 53.30 & 92.0 \\
Percentile clip 99.95\% & --- & \textbf{0.0} \\
Block-512 (no clip) & 72.74 & \textbf{12.0} \\
\rowcolor{beaconbg}\textbf{BEACON-SW} (128 / FP16 / core=0 / SW6) & \textbf{54.28} & \textbf{92.0} \\
\bottomrule
\end{tabular}
\end{center}
{\footnotesize \textit{Earlier local runs; raw log not committed (documented in \texttt{docs/PROJECT\_CONTEXT.md} \S4.1).}}\\[0.3em]
Tensor-wide percentile clipping clips structured weight channels; Block-512 stretches min/max grids too far. Keeping \textbf{Block-128 + FP16 metadata + no clipping + GPTQ} keeps 95--102\% of matched-FP16 quality on 7B--8B.
```

---

## Pitch Line (0:00–0:35)

> "Original BEACON leaves two bottlenecks: up to 1.31 GB locked in a 16-bit protected core, and 3-bit MLPs that hurt reasoning. When we tried naively shrinking metadata with Block-512 or percentile clipping, accuracy collapsed to 0–12%. Switching to Block-128 with FP16 metadata, zero clipping, and sequential GPTQ keeps accuracy intact while cutting storage 17 to 26 percent."
