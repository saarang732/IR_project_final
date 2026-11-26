# Mistral-7B compression experiment

- **Model** — Mistral-7B-Instruct v0.1
- **Experiment** — BEACON-SW post-training quantization, evaluated against matched FP16
- **Hardware** — Two NVIDIA Tesla T4 GPUs on Kaggle

## Question

Can we make Mistral-7B smaller while keeping its task scores close to FP16? The storage goal was **5.00 GB or less**.

## What we did

The Bose–Einstein solver allocated precision across the model’s 32 decoder layers. The four-bit minimum led to an allocation of four to six bits. GPTQ used calibration examples to adjust for rounding error in blocks of 128, and we preserved six detected outlier weights in FP16. The model was never retrained. We then evaluated both versions on the same examples and prompts. [Frozen configuration](../../configs/beacon_sw/final.json) · [Stage A log](evidence/stage-a.txt) · [Stage B log](evidence/stage-b.txt)

## Results

**Packed storage fell from 5.899 GB to 4.354 GB, a 26.18% reduction** versus the average Original BEACON storage across the four tasks. The 4.354 GB figure comes from the model’s packed-byte audit. [Full scores and byte audit](evidence/summary.json)

| Metric | Examples | FP16 | BEACON-SW | Change |
|---|---:|---:|---:|---:|
| SST-2 accuracy | 50 | 96.00% | 88.00% | −8.00 pp |
| GSM8K strict accuracy | 50 | 30.00% | 30.00% | 0.00 pp |
| SQuAD v2 F1 | 45 answerable of 100 | 76.45 | 73.34 | −3.11 points |
| SQuAD v2 exact match | 45 answerable of 100 | 60.00% | 55.56% | −4.44 pp |
| CNN/DailyMail ROUGE-L | 100 | 24.91 | 25.73 | +0.82 points |

We met the storage target. GSM8K held steady on the 50 matched examples and summarization improved slightly. Sentiment accuracy and question answering declined. The historical Original BEACON GSM8K score of 41.25% came from a separate evaluation. This experiment establishes parity with FP16 on the tested GSM8K sample, and recovery versus Original BEACON remains untested under these conditions. [Original BEACON baseline](../../data/mistral-7b__BOSESIR.json)

## Poster Methods box

We assign four to six bits per layer using the Bose–Einstein solver, with a minimum of four bits. GPTQ compensates for rounding error in blocks of 128, and six outlier weights retain FP16 precision. On Mistral-7B-Instruct, this gave **4.354 GB** of packed storage and **30.0% GSM8K accuracy**, equal to FP16 on the same 50 examples.

## Short speaking notes

> We wanted to see how much space we could save on Mistral-7B. The solver assigns precision across the layers, and GPTQ reduces the error from rounding weights. We keep six outlier weights in FP16. That gives us 4.35 GB of packed storage, about 26% below Original BEACON. The compressed model matched FP16 on our 50 GSM8K examples. We saw a small gain in summarization and losses on sentiment and question answering.

## Results and provenance

The Kaggle run used frozen source commit `8b3260dd1057d1396b98674916a95e1b297c2870`. Both checkpoint files are byte-identical, all scores agree with their run logs, and the GPU host passed 12 tests. [Data JSON](../../data/mistral-7b__BEACON_SW.json) · [Checkpoint JSON](../../results/beacon_sw/mistral-7b__BEACON_SW.json) · [GPU host test log](evidence/gpu-host-tests.txt) · [Naitik’s coordinate handoff](NAITIK_HANDOFF.md)
