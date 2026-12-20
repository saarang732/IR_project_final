# Rishabh’s Mistral-7B track

The benchmark and handoff are complete. The live run used two Tesla T4s. BEACON-SW reached 4.354 GB of packed storage, a 26.18% reduction against the historical Original BEACON mean. On 50 matched GSM8K examples, FP16 and BEACON-SW both scored 30%.

[One-page handoff](readme-rizsahay.md) · [PDF](handoff-rizsahay.pdf)

| What you need | Where to find it |
|---|---|
| Results and speaking notes | [Experiment summary](EXPERIMENT.md) |
| Paste-ready text for poster Block 4 | [Solver + GPTQ](POSTER_BOX.md) |
| Six super-weight coordinates for Naitik | [Coordinate handoff](NAITIK_HANDOFF.md) |
| Exact metrics, storage and run environment | [Machine-readable result summary](evidence/summary.json) |
| GPU evidence | [Stage A](evidence/stage-a.txt) · [Stage B](evidence/stage-b.txt) · [GPU host tests](evidence/gpu-host-tests.txt) |
| Result JSONs for team integration | [Data copy](../../data/mistral-7b__BEACON_SW.json) · [Checkpoint copy](../../results/beacon_sw/mistral-7b__BEACON_SW.json) |

## Reproduce the experiment

Use a fresh CUDA checkout of source commit `8b3260dd1057d1396b98674916a95e1b297c2870` and the frozen configuration. The two commands evaluate FP16 and BEACON-SW on the same prompts and examples. The original checkpoint at that commit is an empty placeholder. Move both copies out of the fresh checkout before Stage A so the old ICD-10 placeholder cannot enter the storage average. [Kaggle setup](../README.md#kaggle-gpu-t4-x2-step-by-step-setup) · [Frozen configuration](../../configs/beacon_sw/final.json) · [Original notebook](../../notebooks/rishabh_mistral_7b.ipynb)

```bash
python scripts/run_gpu_suite.py --device cuda --models mistral-7b \
  --tasks sst2 gsm8k --eval-samples 50 --compare-fp16
python scripts/run_gpu_suite.py --device cuda --models mistral-7b \
  --tasks squad_v2 summarization --eval-samples 100 --compare-fp16
```

For storage, use the historical Original BEACON result as the reference. For task scores, use the matched FP16 values from this run. [Project rules](../PROJECT_CONTEXT.md) · [Original BEACON baseline](../../data/mistral-7b__BOSESIR.json)
