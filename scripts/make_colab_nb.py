#!/usr/bin/env python3
"""Builds a perfectly formatted notebooks/beacon_sw_gpu.ipynb for direct GitHub execution in Google Colab."""

import json
import os

cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# BEACON-SW: Bose-Einstein Allocation of Capacity Over Network Layers with Super-Weight Preservation\n",
            "\n",
            "[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hitansh-thakkar/IR-_BoseMem-Memory-Condensation/blob/main/notebooks/beacon_sw_gpu.ipynb)\n",
            "\n",
            "This notebook runs the complete **BEACON-SW** benchmark and ablation suite directly from GitHub on a Google Colab GPU runtime (T4, V100, or A100).\n",
            "\n",
            "### Pipeline Overview:\n",
            "1. **Clone & Setup:** Clones this GitHub repo into `/content` and enters the directory.\n",
            "2. **Super-Weight Detection (Phase 2):** Single-forward-pass hook detection on `mlp.down_proj` and collapse sanity check.\n",
            "3. **Solver Counterfactuals (Phase 4):** Verifies packed storage reduction (>= 15%) with floor p=3 and Block-512 FP16 metadata.\n",
            "4. **Component Ablation (Phase 5):** 5-row component ablation on Qwen2.5-7B.\n",
            "5. **Live Benchmark Suite (Phase 5):** Evaluates quantized models against real HuggingFace test datasets (`gsm8k`, `glue/sst2`, `squad_v2`, `cnn_dailymail`) with resumable checkpointing.\n",
            "6. **Paper Figures & Tables (Phase 6):** Generates Pareto frontier and storage breakdown charts."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 1. Verify GPU Availability\n",
            "!nvidia-smi"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 2. Clone or Update Repository from GitHub\n",
            "import os, sys\n",
            "\n",
            "repo_url = \"https://github.com/hitansh-thakkar/IR-_BoseMem-Memory-Condensation.git\"\n",
            "target_dir = \"/content/IR-_BoseMem-Memory-Condensation\"\n",
            "\n",
            "if not os.path.exists(target_dir):\n",
            "    print(f\"Cloning {repo_url}...\")\n",
            "    !git clone {repo_url} {target_dir}\n",
            "else:\n",
            "    print(f\"{target_dir} already exists. Pulling latest commits...\")\n",
            "    %cd {target_dir}\n",
            "    !git pull origin main\n",
            "\n",
            "%cd {target_dir}\n",
            "if target_dir not in sys.path:\n",
            "    sys.path.insert(0, target_dir)\n",
            "    sys.path.insert(0, os.path.join(target_dir, \"scripts\"))\n",
            "\n",
            "print(\"\\nCurrent Working Directory:\", os.getcwd())"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 3. Install Required Dependencies\n",
            "!pip install -q torch transformers datasets accelerate bitsandbytes scipy matplotlib pyyaml rouge_score\n",
            "print(\"Dependencies installed successfully!\")"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 4. Phase 2: Super-Weight Detection & Sanity-Check Verification\n",
            "# Runs single-forward-pass hook detection and tests logit collapse when super weights are zeroed out\n",
            "from scripts.verify_super_weight import run_model_verification, run_synthetic_verification\n",
            "import torch\n",
            "\n",
            "if torch.cuda.is_available():\n",
            "    print(\"Running real model verification on GPU (Mistral-7B)...\")\n",
            "    # You can change to 'Qwen/Qwen2.5-7B-Instruct' or 'meta-llama/Meta-Llama-3.1-8B-Instruct'\n",
            "    run_model_verification(\"mistralai/Mistral-7B-v0.1\", device=\"cuda\")\n",
            "else:\n",
            "    print(\"Running synthetic verification on CPU...\")\n",
            "    run_synthetic_verification()"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 5. Phase 4: Solver Counterfactual Sweeps & Frozen Config\n",
            "from beacon_sw.counterfactuals import run_counterfactual_sweep, select_top_candidates\n",
            "\n",
            "records = run_counterfactual_sweep()\n",
            "top_candidates = select_top_candidates(records)\n",
            "print(\"Selected Frozen BEACON-SW Config:\")\n",
            "for k, v in top_candidates[0][\"config\"].items():\n",
            "    print(f\"  {k:24s}: {v}\")"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 6. Phase 5: Component Ablation Storage Audit (Qwen2.5-7B)\n",
            "from beacon_sw.ablation import export_ablation_results\n",
            "\n",
            "md_table, latex_table = export_ablation_results()\n",
            "print(\"=== Component Ablation Table ===\")\n",
            "print(md_table)"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 7. Phase 5: Live Benchmark Evaluation with Real Test Datasets\n",
            "# The runner downloads real datasets (GSM8K, SST-2, etc.), performs quantization with super-weight\n",
            "# preservation, evaluates model predictions, and checkpoints per-(model, task) to results/beacon_sw/\n",
            "\n",
            "# Option 1: Fast canary evaluation on Qwen2.5-7B (GSM8K + SST-2, 50 samples each)\n",
            "!python scripts/run_gpu_suite.py --device cuda --models qwen-2.5-7b --tasks gsm8k sst2 --eval-samples 50\n",
            "\n",
            "# Option 2: Full evaluation across all models (uncomment to run full suite):\n",
            "# !python scripts/run_gpu_suite.py --device cuda --models qwen-2.5-7b mistral-7b llama-3_1-8b --eval-samples 100"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 8. Phase 6: Generate Paper Figures & Display Results\n",
            "!python beacon_sw/plot_results.py\n",
            "\n",
            "from IPython.display import Image, display\n",
            "if os.path.exists(\"figures/fig_storage_breakdown.png\"):\n",
            "    print(\"Storage Breakdown Chart:\")\n",
            "    display(Image(\"figures/fig_storage_breakdown.png\"))\n",
            "if os.path.exists(\"figures/fig_pareto_sw.png\"):\n",
            "    print(\"Quality vs Storage Pareto Frontier:\")\n",
            "    display(Image(\"figures/fig_pareto_sw.png\"))"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 9. Download Checkpoint Results & Paper Figures to Local Machine\n",
            "from google.colab import files\n",
            "import glob\n",
            "\n",
            "for fig_path in glob.glob(\"figures/*_sw.*\"): \n",
            "    files.download(fig_path)\n",
            "if os.path.exists(\"tables/tab_main.tex\"):\n",
            "    files.download(\"tables/tab_main.tex\")\n",
            "for ckpt in glob.glob(\"results/beacon_sw/*.json\"):\n",
            "    files.download(ckpt)\n",
            "print(\"Download initiated!\")"
        ]
    }
]

nb_data = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {
            "provenance": []
        },
        "language_info": {
            "name": "python"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 2
}

output_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "notebooks", "beacon_sw_gpu.ipynb"))
with open(output_path, "w") as f:
    json.dump(nb_data, f, indent=2)

print(f"Successfully generated {output_path}")
