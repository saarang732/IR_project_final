# Mistral-7B handoff

**Rishabh Sahay · Track 3 · Branch `rizsahay`**

All four matched FP16 and BEACON-SW evaluations are complete on two Tesla T4s. Packed storage was **4.354 GB**, down **26.18%** from the historical Original BEACON mean. Both versions scored **30.0% on the same 50 GSM8K examples**.

## Where to find the work

| Repository path | What’s inside |
|---|---|
| [`docs/rishabh/EXPERIMENT.md`](EXPERIMENT.md) | Method, full results table, poster Methods box, and short speaking notes. |
| [`docs/rishabh/NAITIK_HANDOFF.md`](NAITIK_HANDOFF.md) | Six detected weights with their layer, row, column, FP16 value, and spike score. |
| [`data/mistral-7b__BEACON_SW.json`](../../data/mistral-7b__BEACON_SW.json) and [`results/beacon_sw/mistral-7b__BEACON_SW.json`](../../results/beacon_sw/mistral-7b__BEACON_SW.json) | Two identical result files with all four BEACON-SW and matched FP16 scores. |

## Proof of work

The evidence is grouped under [`docs/rishabh/evidence/`](evidence/).

| Evidence file | What it shows |
|---|---|
| [`summary.json`](evidence/summary.json) | Exact scores, packed bytes, source commit, and GPU and software environment. |
| [`stage-a.txt`](evidence/stage-a.txt) and [`stage-b.txt`](evidence/stage-b.txt) | The live Kaggle logs for SST-2 and GSM8K, then SQuAD v2 and CNN/DailyMail. |
| [`super_weights.json`](evidence/super_weights.json) | Raw detector records from both stages. Both returned the same six coordinates. |
| [`gpu-host-tests.txt`](evidence/gpu-host-tests.txt) | All 12 tests passed on the GPU host. |

[Track index and reproduction commands](README.md) · [Print-friendly PDF](handoff-rizsahay.pdf)
