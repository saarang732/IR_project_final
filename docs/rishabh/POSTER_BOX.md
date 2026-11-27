# Method: Solver + GPTQ

**Solver.** Bose–Einstein allocation sets 4–6 bits per Mistral layer.

**Quantize after training.** Sequential GPTQ uses calibration data to correct rounding error in 128-weight blocks. Six super weights stay in FP16.

**Mistral-7B.** **4.354 GB** packed, **26.18% less** than Original BEACON. **30% GSM8K**, matching FP16 on 50 examples.

## LaTeX for Block 4

Replace the `\slot{...}{...}` placeholder at the bottom of column 1 with this text. Keep the existing block title.

```latex
\textbf{Solver.} Bose--Einstein allocation sets 4--6 bits per Mistral layer.

\textbf{Quantize after training.} Sequential GPTQ uses calibration data to correct
rounding error in 128-weight blocks. Six super weights stay in FP16.

\textbf{Mistral-7B.} \textbf{4.354\,GB} packed, \textbf{26.18\% less} than
Original BEACON. \textbf{30\% GSM8K}, matching FP16 on 50 examples.
```

[Verified scores and storage audit](evidence/summary.json)
