#!/usr/bin/env python3
"""Builds notebooks/beacon_sw_gpu.ipynb supporting private GitHub repos and Colab secrets."""

import json
import os

cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# BEACON-SW: Bose-Einstein Allocation of Capacity Over Network Layers with Super-Weight Preservation\n",
            "\n",
            "This notebook runs the complete **BEACON-SW** benchmark and ablation suite on Colab or Kaggle GPU runtimes (T4, T4 x2, V100, L4, or A100).\n",
            "\n",
            "### Private Repository Setup:\n",
            "Since this repository is **private**, choose either:\n",
            "- **Option A (Zero Tokens):** Drag & drop `repo.zip` into the Colab Files sidebar on the left.\n",
            "- **Option B (GitHub Token):** Provide a GitHub Personal Access Token (PAT) via Colab Secrets (🔑 on sidebar) or when prompted."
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
            "# 2. Working Directory & Repository Setup\n",
            "import os, sys, getpass\n",
            "\n",
            "# Check if current directory is already the repository root\n",
            "if os.path.exists(\"scripts/run_gpu_suite.py\") and os.path.exists(\"beacon_sw\"):\n",
            "    print(\"Already inside the repository:\", os.getcwd())\n",
            "else:\n",
            "    target_dir = \"/content/IR-_BoseMem-Memory-Condensation\"\n",
            "    repo_name = \"hitansh-thakkar/IR-_BoseMem-Memory-Condensation.git\"\n",
            "\n",
            "    # Choice A: Unzip repo.zip if uploaded directly\n",
            "    if os.path.exists(\"/content/repo.zip\") and not os.path.exists(target_dir):\n",
            "        print(\"Found uploaded repo.zip. Unzipping...\")\n",
            "        !unzip -q /content/repo.zip -d {target_dir}\n",
            "\n",
            "    # Choice B: Clone from private GitHub using Token\n",
            "    elif not os.path.exists(target_dir):\n",
            "        token = None\n",
            "        # 1. Try reading from Colab Secrets (Key icon on left sidebar)\n",
            "        try:\n",
            "            from google.colab import userdata\n",
            "            token = userdata.get('GITHUB_TOKEN')\n",
            "            print(\"Loaded GITHUB_TOKEN from Colab Secrets.\")\n",
            "        except Exception:\n",
            "            pass\n",
            "\n",
            "        # 2. If not found in Secrets, prompt securely\n",
            "        if not token:\n",
            "            token = getpass.getpass(\"Enter GitHub Personal Access Token (leave blank to try public clone): \").strip()\n",
            "\n",
            "        if token:\n",
            "            clone_url = f\"https://x-access-token:{token}@github.com/{repo_name}\"\n",
            "        else:\n",
            "            clone_url = f\"https://github.com/{repo_name}\"\n",
            "\n",
            "        print(\"Cloning repository...\")\n",
            "        !git clone {clone_url} {target_dir}\n",
            "\n",
            "    if os.path.exists(target_dir):\n",
            "        %cd {target_dir}\n",
            "\n",
            "cwd = os.getcwd()\n",
            "if cwd not in sys.path:\n",
            "    sys.path.insert(0, cwd)\n",
            "if os.path.join(cwd, \"scripts\") not in sys.path:\n",
            "    sys.path.insert(0, os.path.join(cwd, \"scripts\"))\n",
            "\n",
            "print(\"Working directory configured:\", os.getcwd())"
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
            "# Flush any lingering tensors first so maximum GPU memory is available\n",
            "import gc, torch\n",
            "gc.collect()\n",
            "if torch.cuda.is_available():\n",
            "    torch.cuda.empty_cache()\n",
            "    for idx in range(torch.cuda.device_count()):\n",
            "        free_gb, total_gb = [b / (1024**3) for b in torch.cuda.mem_get_info(idx)]\n",
            "        name = torch.cuda.get_device_name(idx)\n",
            "        print(f\"GPU cuda:{idx} ({name}) Free VRAM: {free_gb:.2f} GiB / {total_gb:.2f} GiB\")\n",
            "\n",
            "# Option 1: Fast canary evaluation on Qwen2.5-7B (SST-2 + GSM8K, 50 samples each, GPTQ + SW)\n",
            "!python scripts/run_gpu_suite.py --device cuda --models qwen-2.5-7b --tasks sst2 gsm8k --eval-samples 50 --overwrite\n",
            "\n",
            "# Option 2: Full evaluation across all models / tasks:\n",
            "# !python scripts/run_gpu_suite.py --device cuda --models qwen-2.5-7b mistral-7b llama-3_1-8b --eval-samples 100\n",
            "\n",
            "# Option 3: 5-Row Component Ablation on Qwen2.5-7B:\n",
            "# !python scripts/run_gpu_suite.py --device cuda --ablation --eval-samples 50"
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
