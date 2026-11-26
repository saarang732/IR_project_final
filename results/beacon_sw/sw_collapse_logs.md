# Live GPU Super-Weight Collapse Logs

## Mistral-7B-v0.1 (Yu et al. Reference [1, 2070, 7310]) (`mistralai/Mistral-7B-v0.1`)
```text
=== Verifying Super Weight for mistralai/Mistral-7B-v0.1 on cuda ===
Loading tokenizer & model mistralai/Mistral-7B-v0.1...
Running single-forward-pass Super Weight detection...
  Rank 1: Layer 1 [2070, 7310] in model.layers.1.mlp.down_proj, spike score: 387996370.72
  Rank 2: Layer 0 [3878, 2354] in model.layers.0.mlp.down_proj, spike score: 437034.41
  Rank 3: Layer 31 [53, 2187] in model.layers.31.mlp.down_proj, spike score: 85524.11
Reference coordinate for mistralai/Mistral-7B-v0.1: Layer 1 [2070, 7310]

[Baseline Generation]:
"The key insight behind transformer architectures is that the self-attention mechanism can be used to model the relationships between different parts of a sequence. This is a powerful idea, and it has"

Zeroed out coordinate: Layer 1 [2070, 7310]
[Collapsed Generation]:
"The key insight behind transformer architectures is not.
 answ. . . . .................."

Restored super weight to original FP16 value.
Cleaned up model and VRAM cache.
```

## Mistral-7B-Instruct-v0.1 (`mistralai/Mistral-7B-Instruct-v0.1`)
```text
=== Verifying Super Weight for mistralai/Mistral-7B-Instruct-v0.1 on cuda ===
Loading tokenizer & model mistralai/Mistral-7B-Instruct-v0.1...
Running single-forward-pass Super Weight detection...
  Rank 1: Layer 1 [2070, 7310] in model.layers.1.mlp.down_proj, spike score: 480119240.21
  Rank 2: Layer 31 [53, 2187] in model.layers.31.mlp.down_proj, spike score: 60440.36
  Rank 3: Layer 19 [2070, 5496] in model.layers.19.mlp.down_proj, spike score: 17832.91
Reference coordinate for mistralai/Mistral-7B-Instruct-v0.1: Layer 1 [2070, 7310]

[Baseline Generation]:
"The key insight behind transformer architectures is that self-attention mechanisms can be used to capture long-range dependencies in sequences. This allows transformers to achieve state-of-the-"

Zeroed out coordinate: Layer 1 [2070, 7310]
[Collapsed Generation]:
"The key insight behind transformer architectures is that the self-attention mechanism allows the model to weigh the importance of different input elements when computing the output. This enables the model to capture long"

Restored super weight to original FP16 value.
Cleaned up model and VRAM cache.
```

## Qwen2.5-7B-Instruct (`Qwen/Qwen2.5-7B-Instruct`)
```text
=== Verifying Super Weight for Qwen/Qwen2.5-7B-Instruct on cuda ===
Loading tokenizer & model Qwen/Qwen2.5-7B-Instruct...
Running single-forward-pass Super Weight detection...
  Rank 1: Layer 26 [458, 5891] in model.layers.26.mlp.down_proj, spike score: 6629498.88
  Rank 2: Layer 3 [458, 16645] in model.layers.3.mlp.down_proj, spike score: 5091511.78
  Rank 3: Layer 4 [458, 13448] in model.layers.4.mlp.down_proj, spike score: 1796992.57
Reference coordinate for Qwen/Qwen2.5-7B-Instruct: Layer 1 [1536, 4864]

[Baseline Generation]:
"The key insight behind transformer architectures is that they can learn to represent the meaning of a word in a sentence by considering the context of other words. This is achieved through self-attention mechanisms"

Zeroed out coordinate: Layer 26 [458, 5891]
[Collapsed Generation]:
"The key insight behind transformer architectures is that they can learn to represent the meaning of a word in a sentence by considering the context of other words. This is achieved through self-attention mechanisms"

Restored super weight to original FP16 value.
Cleaned up model and VRAM cache.
```

# Step C: Top-6 Detection + Perplexity (live GPU)

## mistral-7b-base (`mistralai/Mistral-7B-v0.1`)

| Rank | Layer | [row, col] | weight | spike_score | PPL (this one zeroed) |
|---|---|---|---|---|---|
| 1 | 1 | [2070, 7310] | -0.273438 | 387996370.72 | 4300.984 |
| 2 | 0 | [3878, 2354] | -0.050293 | 437034.41 | 6.384 |
| 3 | 31 | [53, 2187] | 0.0849609 | 85524.11 | 6.471 |
| 4 | 30 | [2070, 630] | 0.00723267 | 24356.59 | 6.423 |
| 5 | 8 | [2070, 12616] | 0.0480957 | 9311.62 | 6.416 |
| 6 | 19 | [2070, 1816] | 0.0654297 | 5616.02 | 6.424 |

PPL baseline **6.422** | all 6 zeroed **3719.533** | restored **6.422**

```text
[Baseline]  The key insight behind transformer architectures is that the self-attention mechanism can be used to model the relationships between different parts of a sequence. This is a powerful idea, and it has
[All-6 zeroed] The key insight behind transformer architectures is.
 answ to. . . . ... . ............
```

## mistral-7b-instruct (`mistralai/Mistral-7B-Instruct-v0.1`)

| Rank | Layer | [row, col] | weight | spike_score | PPL (this one zeroed) |
|---|---|---|---|---|---|
| 1 | 1 | [2070, 7310] | -0.292969 | 480119240.21 | 9.691 |
| 2 | 31 | [53, 2187] | 0.0883789 | 60440.36 | 8.817 |
| 3 | 19 | [2070, 5496] | -0.213867 | 17832.91 | 8.723 |
| 4 | 0 | [3878, 2354] | -0.0415039 | 13910.31 | 8.719 |
| 5 | 30 | [2070, 630] | 0.00494385 | 10460.12 | 8.738 |
| 6 | 8 | [2070, 10855] | 0.192383 | 6554.69 | 8.724 |

PPL baseline **8.739** | all 6 zeroed **9.539** | restored **8.739**

```text
[Baseline]  The key insight behind transformer architectures is that self-attention mechanisms can be used to capture long-range dependencies in sequences. This allows transformers to achieve state-of-the-
[All-6 zeroed] The key insight behind transformer architectures is that the self-attention mechanism allows the model to weigh the importance of different input elements when computing the output. This enables the model to capture long
```

## qwen-2.5-7b (`Qwen/Qwen2.5-7B-Instruct`)

| Rank | Layer | [row, col] | weight | spike_score | PPL (this one zeroed) |
|---|---|---|---|---|---|
| 1 | 26 | [458, 5891] | 0.796875 | 6629498.88 | 8.384 |
| 2 | 3 | [458, 16645] | -0.605469 | 5091511.78 | 7.244 |
| 3 | 4 | [458, 13448] | -0.664062 | 1796992.57 | 7.247 |
| 4 | 11 | [2570, 3676] | 0.632812 | 301935.08 | 7.246 |
| 5 | 27 | [46, 16992] | 0.0957031 | 181953.36 | 7.147 |
| 6 | 1 | [2570, 4614] | 0.00970459 | 162876.22 | 7.244 |

PPL baseline **7.236** | all 6 zeroed **8.302** | restored **7.236**

```text
[Baseline]  The key insight behind transformer architectures is that they can learn to represent the meaning of a word in a sentence by considering the context of other words. This is achieved through self-attention mechanisms
[All-6 zeroed] The key insight behind transformer architectures is that they can learn to represent the meaning of a sequence of words in a continuous vector space. This allows them to capture complex relationships between words and phrases
```

