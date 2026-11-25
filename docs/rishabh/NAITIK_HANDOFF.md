# Mistral super-weight handoff for Naitik

Both GPU stages found the same six coordinates in `mistralai/Mistral-7B-Instruct-v0.1`. The detector used the prompt “The key insight behind transformer architectures is”. All six weights are in `model.layers.<layer>.mlp.down_proj`. Layer, row and column are zero-indexed.

| Rank | Layer | Row | Column | FP16 weight | Spike score |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 2070 | 7310 | −0.29296875 | 480,119,240.21 |
| 2 | 31 | 53 | 2187 | 0.08837891 | 60,440.36 |
| 3 | 19 | 2070 | 5496 | −0.21386719 | 17,832.91 |
| 4 | 0 | 3878 | 2354 | −0.04150391 | 13,910.31 |
| 5 | 30 | 2070 | 630 | 0.00494385 | 10,460.12 |
| 6 | 8 | 2070 | 10855 | 0.19238281 | 6,554.69 |

The top Instruct coordinate **layer 1, row 2070, column 7310** matches the existing Mistral reference. For the collapse and restoration comparison, this is the coordinate to check first. The table records detection and preservation during quantization. The zero-out and restoration outcomes belong to Naitik’s own experiment. [Reference config](../../configs/beacon_sw/super_weights.json) · [Naitik’s track guide](../NAITIK.md)

Use the JSON for full precision and the module names from both stages. [Coordinate JSON](evidence/super_weights.json) · [Stage A log](evidence/stage-a.txt) · [Stage B log](evidence/stage-b.txt)
