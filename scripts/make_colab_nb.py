#!/usr/bin/env python3
"""Builds shared and per-teammate Colab/Kaggle notebooks under notebooks/."""

import json
import os
from typing import Any, Dict, List


def _md(lines: List[str]) -> Dict[str, Any]:
    return {"cell_type": "markdown", "metadata": {}, "source": [l if l.endswith("\n") else f"{l}\n" for l in lines]}


def _code(lines: List[str]) -> Dict[str, Any]:
    src = []
    for idx, l in enumerate(lines):
        if idx < len(lines) - 1 and not l.endswith("\n"):
            src.append(f"{l}\n")
        else:
            src.append(l)
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src}


def _common_setup_cells(
    title: str,
    intro_lines: List[str],
    require_hf_token: bool = False,
) -> List[Dict[str, Any]]:
    cells = [
        _md([f"# {title}", "", *intro_lines]),
        _code([
            "# 1. Verify GPU Hardware & Free VRAM Across All Visible CUDA Devices",
            "!nvidia-smi",
            "import torch",
            "if torch.cuda.is_available():",
            "    for idx in range(torch.cuda.device_count()):",
            "        free_gb, total_gb = [b / (1024**3) for b in torch.cuda.mem_get_info(idx)]",
            "        print(f'GPU cuda:{idx} ({torch.cuda.get_device_name(idx)}) Free: {free_gb:.2f} / {total_gb:.2f} GiB')",
            "else:",
            "    print('WARNING: No CUDA GPU detected! Switch runtime to GPU (T4 / T4 x2 / L4 / A100).')",
        ]),
        _code([
            "# 2. Working Directory & Repository Setup (Supports Both Kaggle & Google Colab)",
            "import os, sys, glob, getpass",
            "",
            "if os.path.exists('scripts/run_gpu_suite.py') and os.path.exists('beacon_sw'):",
            "    print('Already inside repository root:', os.getcwd())",
            "else:",
            "    base_dir = '/content' if os.path.exists('/content') else ('/kaggle/working' if os.path.exists('/kaggle/working') else os.getcwd())",
            "    target_dir = os.path.join(base_dir, 'IR-_BoseMem-Memory-Condensation')",
            "    repo_name = 'hitansh-thakkar/IR-_BoseMem-Memory-Condensation.git'",
            "",
            "    zip_candidates = ['/content/repo.zip', '/kaggle/working/repo.zip'] + glob.glob('/kaggle/input/**/repo.zip', recursive=True)",
            "    found_zip = next((p for p in zip_candidates if os.path.exists(p)), None)",
            "",
            "    if found_zip and not os.path.exists(target_dir):",
            "        print('Unzipping uploaded bundle:', found_zip)",
            "        !unzip -q \"{found_zip}\" -d \"{target_dir}\"",
            "    elif not os.path.exists(target_dir):",
            "        token = os.environ.get('GITHUB_TOKEN', '').strip() or None",
            "        if not token:",
            "            try:",
            "                from google.colab import userdata",
            "                token = userdata.get('GITHUB_TOKEN')",
            "            except Exception:",
            "                pass",
            "        if not token:",
            "            try:",
            "                from kaggle_secrets import UserSecretsClient",
            "                token = UserSecretsClient().get_secret('GITHUB_TOKEN')",
            "            except Exception:",
            "                pass",
            "        if not token:",
            "            token = getpass.getpass('Enter GitHub PAT (or leave blank for public clone): ').strip() or None",
            "        clone_url = f'https://x-access-token:{token}@github.com/{repo_name}' if token else f'https://github.com/{repo_name}'",
            "        !git clone {clone_url} \"{target_dir}\"",
            "",
            "    if os.path.exists(target_dir):",
            "        %cd \"{target_dir}\"",
            "        # Pull latest main cleanly if already cloned",
            "        if os.path.exists('.git'):",
            "            !git pull origin main || true",
            "",
            "cwd = os.getcwd()",
            "for p in (cwd, os.path.join(cwd, 'scripts')):",
            "    if p not in sys.path:",
            "        sys.path.insert(0, p)",
            "print('Configured working directory:', cwd)",
        ]),
        _code([
            "# 3. Install Dependencies & Run Quick CPU Unit Sanity Check",
            "!pip install -q torch transformers datasets accelerate bitsandbytes scipy matplotlib pyyaml rouge_score",
            "!PYTHONPATH=. pytest tests/ -q",
        ]),
    ]

    if require_hf_token:
        cells.append(_code([
            "# 3b. HuggingFace Token Setup (Required for Gated Llama-3.1-8B-Instruct)",
            "import os, getpass",
            "hf_token = os.environ.get('HF_TOKEN', '').strip() or None",
            "if not hf_token:",
            "    try:",
            "        from google.colab import userdata",
            "        hf_token = userdata.get('HF_TOKEN')",
            "    except Exception:",
            "        pass",
            "if not hf_token:",
            "    try:",
            "        from kaggle_secrets import UserSecretsClient",
            "        hf_token = UserSecretsClient().get_secret('HF_TOKEN')",
            "    except Exception:",
            "        pass",
            "if not hf_token:",
            "    hf_token = getpass.getpass('Enter HF_TOKEN (accepted Meta Llama-3.1 license required): ').strip()",
            "os.environ['HF_TOKEN'] = hf_token",
            "from huggingface_hub import login",
            "login(token=hf_token, add_to_git_credential=False)",
            "print('HuggingFace authentication configured.')",
        ]))

    return cells


def _download_cell(bundle_name: str, patterns: List[str]) -> Dict[str, Any]:
    pat_list = ", ".join(repr(p) for p in patterns)
    return _code([
        f"# Export & Download Output Artifacts ({bundle_name})",
        "import glob, os, shutil, zipfile",
        "from IPython.display import FileLink, display",
        "",
        f"bundle_zip = '{bundle_name}.zip'",
        f"patterns = [{pat_list}]",
        "collected = []",
        "for pat in patterns:",
        "    collected.extend(sorted(glob.glob(pat)))",
        "collected = sorted(set(p for p in collected if os.path.exists(p)))",
        "",
        "if not collected:",
        "    print('No matching artifact files found yet.')",
        "else:",
        "    with zipfile.ZipFile(bundle_zip, 'w', zipfile.ZIP_DEFLATED) as zf:",
        "        for p in collected:",
        "            zf.write(p)",
        "            print('  Packed:', p)",
        "    # Copy zip to /kaggle/working if we are inside a subdir on Kaggle",
        "    if os.path.exists('/kaggle/working') and os.path.abspath(bundle_zip) != f'/kaggle/working/{bundle_zip}':",
        "        shutil.copy2(bundle_zip, f'/kaggle/working/{bundle_zip}')",
        "    try:",
        "        from google.colab import files",
        "        files.download(bundle_zip)",
        "    except Exception:",
        "        print(f'Ready to download {bundle_zip} (click link below or check Kaggle Output files):')",
        "        display(FileLink(bundle_zip))",
    ])


def _vram_reset_snippet() -> List[str]:
    return [
        "import gc, torch",
        "gc.collect()",
        "if torch.cuda.is_available():",
        "    torch.cuda.empty_cache()",
    ]


def _make_benchmark_track_cells(
    person: str,
    model_key: str,
    repo_id: str,
    hf_note: str,
    overwrite_canary: bool = False,
) -> List[Dict[str, Any]]:
    ow_flag = " --overwrite" if overwrite_canary else ""
    return [
        _md([
            f"## Step A — Canary Run (`{model_key}`: `sst2` + `gsm8k`, 50 samples + matched FP16)",
            f"{hf_note}",
            "Run this first to verify super-weight coordinates and GPTQ retention before running long generation tasks.",
        ]),
        _code([
            *_vram_reset_snippet(),
            f"!python scripts/run_gpu_suite.py --device cuda --models {model_key} --tasks sst2 gsm8k --eval-samples 50 --compare-fp16{ow_flag}",
        ]),
        _md([
            f"## Step B — Remaining Tasks (`squad_v2` + `summarization`, 100 samples + matched FP16)",
            "Checkpoints auto-resume safely without re-running completed tasks or overwriting `sst2`/`gsm8k`.",
        ]),
        _code([
            *_vram_reset_snippet(),
            f"!python scripts/run_gpu_suite.py --device cuda --models {model_key} --tasks squad_v2 summarization --eval-samples 100 --compare-fp16",
        ]),
        _md(["## Step C — Verify Checkpoint JSON & Preview Local Pareto / Storage Plots"]),
        _code([
            "import json, os",
            "from IPython.display import Image, display",
            f"ckpt_path = 'results/beacon_sw/{model_key}__BEACON_SW.json'",
            "with open(ckpt_path) as f:",
            "    ckpt = json.load(f)",
            "print('Weights GB:', ckpt.get('weights_gb'))",
            "print('Quantized Tasks:', list(ckpt.get('beacon_sw', {}).keys()))",
            "print('Matched FP16 Tasks:', ckpt.get('fp16_matched', {}))",
            "for t, d in ckpt.get('beacon_sw', {}).items():",
            "    print(f'  {t:15s}:', d.get('task_metrics'))",
            "",
            "!PYTHONPATH=. python beacon_sw/plot_results.py",
            "for img in ('figures/fig_pareto_sw.png', 'figures/fig_storage_breakdown.png'):",
            "    if os.path.exists(img):",
            "        display(Image(img))",
        ]),
        _download_cell(
            f"{person}_{model_key}_outputs",
            [
                f"results/beacon_sw/{model_key}__BEACON_SW*.json",
                f"data/{model_key}__BEACON_SW*.json",
                "figures/*_sw.png",
            ],
        ),
    ]


def build_all_notebooks() -> Dict[str, List[Dict[str, Any]]]:
    specs: Dict[str, List[Dict[str, Any]]] = {}

    # 0. Shared Generic Notebook (beacon_sw_gpu.ipynb)
    specs["beacon_sw_gpu.ipynb"] = [
        *_common_setup_cells(
            "BEACON-SW: Bose-Einstein Allocation with Super-Weight Preservation",
            [
                "Shared benchmark & ablation notebook supporting **Google Colab** and **Kaggle (`T4 x2` / P100 / L4 / A100)**.",
                "For individual role-specific checklists and turnkey commands, open your personal notebook under `notebooks/<your_name>_*.ipynb` or read `docs/README.md`.",
            ],
        ),
        _code([
            "# 4. Super-Weight Detection & Collapse Sanity Check (Synthetic on CPU, Mistral-7B on GPU)",
            "from scripts.verify_super_weight import run_model_verification, run_synthetic_verification",
            "import torch",
            "if torch.cuda.is_available():",
            "    run_model_verification('mistralai/Mistral-7B-v0.1', device='cuda')",
            "else:",
            "    run_synthetic_verification()",
        ]),
        _code([
            "# 5. Read-Only Counterfactual & Ablation Storage Audit",
            "from beacon_sw.counterfactuals import run_counterfactual_sweep, select_top_candidates",
            "from beacon_sw.ablation import export_ablation_results",
            "top = select_top_candidates(run_counterfactual_sweep())[0]",
            "print('Top Config:', top['config'])",
            "md_table, _ = export_ablation_results()",
            "print(md_table)",
        ]),
        _code([
            "# 6. Live GPU Benchmark Example (Qwen2.5-7B Canary with Matched FP16 Baseline)",
            *_vram_reset_snippet(),
            "!python scripts/run_gpu_suite.py --device cuda --models qwen-2.5-7b --tasks sst2 gsm8k --eval-samples 50 --compare-fp16",
        ]),
        _code([
            "# 7. Generate Paper Figures & Display Results",
            "!PYTHONPATH=. python beacon_sw/plot_results.py",
            "from IPython.display import Image, display",
            "import os",
            "for fig in ('figures/fig_storage_breakdown.png', 'figures/fig_pareto_sw.png'):",
            "    if os.path.exists(fig):",
            "        display(Image(fig))",
        ]),
        _download_cell("beacon_sw_shared_outputs", ["figures/*_sw.*", "tables/tab_*.tex", "results/beacon_sw/*.json"]),
    ]

    # 1. Rohan: Qwen2.5-7B (--fp16-only calibration + final merge)
    specs["rohan_qwen_2_5_7b.ipynb"] = [
        *_common_setup_cells(
            "Track 1 (Rohan): Qwen2.5-7B-Instruct Calibration & Final Asset Merge",
            [
                "**Read First:** `docs/PROJECT_CONTEXT.md`, `docs/POSTER_PLAN.md`, `docs/ROHAN.md`.",
                "**AI Agent Prompt:** *\"Read `docs/PROJECT_CONTEXT.md`, `docs/POSTER_PLAN.md`, and `docs/ROHAN.md`. Help me preserve my quantized Qwen2.5-7B checkpoint, run `--fp16-only` calibration, merge teammate checkpoints, and regenerate final poster plots/tables.\"*",
                "",
                "### Checklist",
                "- [x] Quantized 4 tasks measured (`5.764 GB`, `98.0% SST-2`, `78.0% GSM8K`, `75.38 F1`, `22.92 ROUGE-L`)",
                "- [ ] Run `--fp16-only` calibration (~5 min on T4 x2) without overwriting quantized tasks",
                "- [ ] Once all teammates commit JSONs, merge `main` & run `plot_results.py`, `ablation.py`, `make_all.py`, `pytest tests/`",
            ],
        ),
        _md([
            "## Step A — Restore/Verify Existing Quantized Qwen Checkpoint, Then Run `--fp16-only` (~5 min)",
            "If running in a fresh Kaggle session, upload your saved `qwen-2.5-7b__BEACON_SW.json` into `results/beacon_sw/` and `data/` before running Step A so quantized results stay intact.",
            "*(If you do NOT have the saved JSON locally yet and need to re-run quantized tasks from scratch, run `--tasks sst2 gsm8k --eval-samples 50 --compare-fp16 --overwrite` instead.)*",
        ]),
        _code([
            *_vram_reset_snippet(),
            "!python scripts/run_gpu_suite.py --device cuda --models qwen-2.5-7b --tasks sst2 gsm8k --eval-samples 50 --fp16-only",
            "!python scripts/run_gpu_suite.py --device cuda --models qwen-2.5-7b --tasks squad_v2 summarization --eval-samples 100 --fp16-only",
        ]),
        _md(["## Step B — Verify Qwen JSON & Final Asset Regeneration (Day 3 Merge)"]),
        _code([
            "import json, os",
            "from IPython.display import Image, display",
            "ckpt_p = 'results/beacon_sw/qwen-2.5-7b__BEACON_SW.json'",
            "if os.path.exists(ckpt_p):",
            "    with open(ckpt_p) as f:",
            "        ck = json.load(f)",
            "    print('Quantized tasks:', list(ck.get('beacon_sw', {}).keys()))",
            "    print('fp16_matched:', ck.get('fp16_matched', {}))",
            "!PYTHONPATH=. python beacon_sw/plot_results.py",
            "!PYTHONPATH=. python beacon_sw/ablation.py",
            "!cd scripts && python make_all.py && cd ..",
            "!PYTHONPATH=. pytest tests/",
            "for img in ('figures/fig_pareto_sw.png', 'figures/fig_storage_breakdown.png'):",
            "    if os.path.exists(img):",
            "        display(Image(img))",
        ]),
        _download_cell(
            "rohan_qwen_and_final_assets",
            [
                "results/beacon_sw/qwen-2.5-7b__BEACON_SW*.json",
                "data/qwen-2.5-7b__BEACON_SW*.json",
                "figures/*_sw.*",
                "tables/tab_*.tex",
            ],
        ),
    ]

    # 2. Hitansh: Llama-3.1-8B-Instruct
    specs["hitansh_llama_3_1_8b.ipynb"] = [
        *_common_setup_cells(
            "Track 2 (Hitansh): Llama-3.1-8B-Instruct GPU Benchmark & Packer Breakdown",
            [
                "**Read First:** `docs/PROJECT_CONTEXT.md`, `docs/POSTER_PLAN.md`, `docs/HITANSH.md`.",
                "**Hardware Warning:** `Meta-Llama-3.1-8B-Instruct` is `~16.06 GB` in FP16 and requires **Kaggle `T4 x2`** (30 GB total VRAM) or a **24 GB GPU** (`L4` / `RTX 3090/4090` / `A100`), plus an accepted Meta license + `HF_TOKEN`.",
                "**AI Agent Prompt:** *\"Read `docs/PROJECT_CONTEXT.md`, `docs/POSTER_PLAN.md`, and `docs/HITANSH.md`. Help me run Llama-3.1-8B-Instruct across all 4 tasks with `--compare-fp16`, verify super-weight coordinates, and commit ONLY my Llama JSONs.\"*",
                "",
                "### Checklist",
                "- [ ] Accept Meta Llama-3.1 license on HuggingFace & set `HF_TOKEN` below",
                "- [ ] Run Step A Canary (`sst2` + `gsm8k`, 50 samples + `--compare-fp16`)",
                "- [ ] Run Step B Remaining Tasks (`squad_v2` + `summarization`, 100 samples + `--compare-fp16`)",
                "- [ ] Check printed super weights & build Poster Packer Diagram (`fig_storage_breakdown.pdf` narrative)",
            ],
            require_hf_token=True,
        ),
        *_make_benchmark_track_cells(
            person="hitansh",
            model_key="llama-3_1-8b",
            repo_id="meta-llama/Meta-Llama-3.1-8B-Instruct",
            hf_note="Target storage: **5.946 GB** (`-20.58%` vs Original BEACON `7.486 GB`).",
        ),
    ]

    # 3. Rishabh: Mistral-7B-Instruct-v0.1
    specs["rishabh_mistral_7b.ipynb"] = [
        *_common_setup_cells(
            "Track 3 (Rishabh): Mistral-7B-Instruct Benchmark & Bose-Einstein Method",
            [
                "**Read First:** `docs/PROJECT_CONTEXT.md`, `docs/POSTER_PLAN.md`, `docs/RISHABH.md`.",
                "**Scope Note:** Mistral single-weight zero-out collapse forensics moved to **Naitik** (`notebooks/naitik_sw_forensics.ipynb`), so you focus cleanly on the 4-task `Mistral-7B` benchmark + Poster Method box.",
                "**AI Agent Prompt:** *\"Read `docs/PROJECT_CONTEXT.md`, `docs/POSTER_PLAN.md`, and `docs/RISHABH.md`. Help me run Mistral-7B-Instruct across all 4 tasks with `--compare-fp16`, verify GSM8K recovery, and commit ONLY my Mistral JSONs.\"*",
                "",
                "### Checklist",
                "- [ ] Run Step A Canary (`sst2` + `gsm8k`, 50 samples + `--compare-fp16`)",
                "- [ ] Run Step B Remaining Tasks (`squad_v2` + `summarization`, 100 samples + `--compare-fp16`)",
                "- [ ] Check GSM8K recovery vs Original BEACON (`41.25%` -> target `~46.5%`) & share printed SW coords with Naitik",
                "- [ ] Write Poster Col 2 Top (**Bose-Einstein Solver $p=3$ + Sequential GPTQ PTQ**)",
            ],
        ),
        *_make_benchmark_track_cells(
            person="rishabh",
            model_key="mistral-7b",
            repo_id="mistralai/Mistral-7B-Instruct-v0.1",
            hf_note="Target storage: **4.375 GB** (`-25.84%` vs Original BEACON `5.899 GB`). Fits on 15 GB T4 or faster on Kaggle `T4 x2`.",
        ),
    ]

    # 4. Swaraj: 5-Row Ablation & Poster Design Lead
    specs["swaraj_ablation.ipynb"] = [
        *_common_setup_cells(
            "Track 4 (Swaraj): 5-Row Component Ablation (Qwen2.5-7B) & Poster Print Lead",
            [
                "**Read First:** `docs/PROJECT_CONTEXT.md`, `docs/POSTER_PLAN.md`, `docs/SWARAJ.md`.",
                "**Scope Note:** `TRACKER.md` & `RESULTS_SUMMARY.md` cleanup moved to **Saarang**, letting you focus 100% on the 5-row GPU ablation + A0 poster layout & print export.",
                "**AI Agent Prompt:** *\"Read `docs/PROJECT_CONTEXT.md`, `docs/POSTER_PLAN.md`, and `docs/SWARAJ.md`. Help me execute `--ablation` on GPU, verify `tables/tab_ablation.tex`, and assemble the 6-person A0 poster.\"*",
                "",
                "### Checklist",
                "- [ ] Run 5-Row Component Ablation (`--ablation --eval-samples 50`: Rows 2–4 RTN `< 5 min`, Row 5 GPTQ `~43 min`)",
                "- [ ] Verify `results/beacon_sw/ablation_qwen25_7b.json` & `tables/tab_ablation.tex`",
                "- [ ] Create shared 3-column A0 poster template & export final 300+ DPI print PDF on Day 3",
            ],
        ),
        _md([
            "## Step A — Execute 5-Row Component Ablation on GPU",
            "Checkpoints after every row into `results/beacon_sw/ablation_qwen25_7b.json` and automatically exports `tables/tab_ablation.tex`.",
        ]),
        _code([
            *_vram_reset_snippet(),
            "!python scripts/run_gpu_suite.py --device cuda --ablation --eval-samples 50",
        ]),
        _md(["## Step B — Inspect Measured Ablation Table & Export Artifacts"]),
        _code([
            "from beacon_sw.ablation import export_ablation_results",
            "md, tex = export_ablation_results()",
            "print(md)",
            "print('\\n--- LaTeX Table (tables/tab_ablation.tex) ---\\n')",
            "print(tex)",
        ]),
        _download_cell("swaraj_ablation_outputs", ["results/beacon_sw/ablation_qwen25_7b.json", "tables/tab_ablation.tex"]),
    ]

    # 5. Naitik: Super-Weight Collapse Forensics & Layer Bit Analysis
    specs["naitik_sw_forensics.ipynb"] = [
        *_common_setup_cells(
            "Track 5 (Naitik): Super-Weight Collapse Forensics & Layer Bit Analysis",
            [
                "**Read First:** `docs/PROJECT_CONTEXT.md`, `docs/POSTER_PLAN.md`, `docs/NAITIK.md`.",
                "**AI Agent Prompt:** *\"Read `docs/PROJECT_CONTEXT.md`, `docs/POSTER_PLAN.md`, and `docs/NAITIK.md`. Help me compute 3-bit elimination layer forensics, capture Mistral/Qwen Super-Weight collapse transcripts, and update `configs/beacon_sw/super_weights.json`.\"*",
                "",
                "### Checklist",
                "- [ ] Run Step A (CPU bit-allocation shift forensics + `dry_pack_audit` -> `results/beacon_sw/layer_bit_forensics.json`)",
                "- [ ] Run Step B (GPU `verify_super_weight.py` on Mistral base, Mistral-Instruct, and Qwen2.5-7B-Instruct -> `results/beacon_sw/sw_collapse_logs.md`)",
                "- [ ] Update Qwen's verified top-6 coords in `configs/beacon_sw/super_weights.json` & design \"1 Scalar Breaks 7B\" poster callout",
            ],
        ),
        _md([
            "## Step A — CPU Per-Layer Bit-Allocation Forensics (`p=2` 3-Bit MLPs vs `p=3` 4-Bit Floor)",
            "Zero GPU needed — computes exact bit histograms across Qwen2.5-7B, Mistral-7B, and Llama-3.1-8B from `data/*__BOSESIR__audit.json`.",
        ]),
        _code([
            "!PYTHONPATH=. python scripts/dry_pack_audit.py",
            "import json, collections, os",
            "from scripts.run_gpu_suite import solve_layer_bits",
            "from scripts.common import load",
            "",
            "with open('configs/beacon_sw/final.json') as f:",
            "    final_cfg = json.load(f)",
            "",
            "report = {}",
            "for m in ('qwen-2.5-7b', 'mistral-7b', 'llama-3_1-8b'):",
            "    orig = load(m, 'BOSESIR', audit=True)['bosesir']['gsm8k']",
            "    orig_hist = collections.Counter()",
            "    for l in orig['per_layer']:",
            "        for p, b in l['assigned_bits_per_proj'].items():",
            "            orig_hist[int(b)] += 1",
            "    sw_assigned, summary = solve_layer_bits(m, final_cfg)",
            "    sw_hist = collections.Counter(int(b) for b in sw_assigned.values())",
            "    report[m] = {'orig_bosesir_hist': dict(sorted(orig_hist.items())), 'beacon_sw_hist': dict(sorted(sw_hist.items())), 'summary': summary}",
            "    print(f'\\n=== {m.upper()} ===')",
            "    print('  Orig BEACON proj bits:', dict(sorted(orig_hist.items())))",
            "    print('  BEACON-SW  proj bits :', dict(sorted(sw_hist.items())))",
            "    print('  3-bit projs eliminated:', orig_hist.get(3, 0), '->', sw_hist.get(3, 0))",
            "",
            "os.makedirs('results/beacon_sw', exist_ok=True)",
            "with open('results/beacon_sw/layer_bit_forensics.json', 'w') as f:",
            "    json.dump(report, f, indent=2)",
            "print('\\nSaved results/beacon_sw/layer_bit_forensics.json')",
        ]),
        _md([
            "## Step B — GPU Single-Scalar Super-Weight Collapse Verification (~5–10 min Total)",
            "Runs each model cleanly with VRAM cleanup in between and logs exact Baseline vs. Collapsed gibberish text into `results/beacon_sw/sw_collapse_logs.md`.",
        ]),
        _code([
            "import subprocess, gc, torch, os",
            "",
            "models = [",
            "    ('Mistral-7B-v0.1 (Yu et al. Reference [1, 2070, 7310])', 'mistralai/Mistral-7B-v0.1'),",
            "    ('Mistral-7B-Instruct-v0.1', 'mistralai/Mistral-7B-Instruct-v0.1'),",
            "    ('Qwen2.5-7B-Instruct', 'Qwen/Qwen2.5-7B-Instruct'),",
            "]",
            "sections = ['# Live GPU Super-Weight Collapse Logs\\n']",
            "for label, repo in models:",
            "    gc.collect()",
            "    if torch.cuda.is_available():",
            "        torch.cuda.empty_cache()",
            "    print(f'\\n>>> Running verify_super_weight on {label} ({repo})...', flush=True)",
            "    res = subprocess.run(",
            "        ['python', 'scripts/verify_super_weight.py', '--model', repo, '--device', 'cuda'],",
            "        capture_output=True, text=True",
            "    )",
            "    out = res.stdout + ('\\n[STDERR]\\n' + res.stderr if res.returncode != 0 else '')",
            "    print(out)",
            "    sections.append(f'## {label} (`{repo}`)\\n```text\\n{out.strip()}\\n```\\n')",
            "",
            "os.makedirs('results/beacon_sw', exist_ok=True)",
            "with open('results/beacon_sw/sw_collapse_logs.md', 'w') as f:",
            "    f.write('\\n'.join(sections))",
            "print('Saved results/beacon_sw/sw_collapse_logs.md')",
        ]),
        _download_cell("naitik_sw_forensics", ["results/beacon_sw/layer_bit_forensics.json", "results/beacon_sw/sw_collapse_logs.md", "configs/beacon_sw/super_weights.json"]),
    ]

    # 6. Saarang: Docs Sync, Pre-Print Audit, Backup GPU Runner
    specs["saarang_audit_backup.ipynb"] = [
        *_common_setup_cells(
            "Track 6 (Saarang): Pre-Print JSON Audit, Backup GPU Runner & Narrative Polish",
            [
                "**Read First:** `docs/PROJECT_CONTEXT.md`, `docs/POSTER_PLAN.md`, `docs/SAARANG.md`.",
                "**AI Agent Prompt:** *\"Read `docs/PROJECT_CONTEXT.md`, `docs/POSTER_PLAN.md`, and `docs/SAARANG.md`. Audit all JSON checkpoints (`fp16_matched` + storage + tasks), help me update `TRACKER.md`/`RESULTS_SUMMARY.md`, and run backup GPU evaluations if any teammate hits quota.\"*",
                "",
                "### Checklist",
                "- [ ] Clean stale numbers in `TRACKER.md` & `RESULTS_SUMMARY.md` to match `configs/beacon_sw/final.json`",
                "- [ ] Run Step A Audit cell confirming all 3 models have `sst2`, `gsm8k`, `squad_v2`, `summarization` + `fp16_matched`",
                "- [ ] Use Step B Backup Runner ONLY for any missing teammate tasks / `--fp16-only` calibration",
                "- [ ] Author Poster Adaptive Weight Decay box & coordinate 6-person ~3.5-min pitch rehearsals",
            ],
        ),
        _md([
            "## Step A — Pre-Print Cross-Model Checkpoint & Figure Audit",
            "Verifies exact task completeness, `fp16_matched` presence, packed storage (`5.764 / 4.375 / 5.946 GB` targets), and ablation rows before exporting final print PDF.",
        ]),
        _code([
            "import json, os, numpy as np",
            "models = {'qwen-2.5-7b': 5.95, 'mistral-7b': 5.00, 'llama-3_1-8b': 6.35}",
            "tasks4 = ['sst2', 'squad_v2', 'gsm8k', 'summarization']",
            "audit_lines = ['# Pre-Print BEACON-SW Checkpoint Audit\\n']",
            "",
            "for m, tgt in models.items():",
            "    p = f'results/beacon_sw/{m}__BEACON_SW.json'",
            "    if not os.path.exists(p):",
            "        p = f'data/{m}__BEACON_SW.json'",
            "    with open(p) as f:",
            "        d = json.load(f)",
            "    sw = d.get('beacon_sw', {})",
            "    fp = d.get('fp16_matched', {})",
            "    gb = d.get('weights_gb', float('nan'))",
            "    done_t = [t for t in tasks4 if any(np.isfinite(v) and v > 0 for v in sw.get(t, {}).get('task_metrics', {}).values())]",
            "    done_fp = [t for t in tasks4 if t in fp and np.isfinite(fp[t]) and fp[t] > 0]",
            "    line = f'- **{m}**: Storage={gb:.3f} GB (target <= {tgt:.2f}) | Quantized={done_t} | FP16_Matched={done_fp}'",
            "    print(line)",
            "    audit_lines.append(line)",
            "",
            "ab_p = 'results/beacon_sw/ablation_qwen25_7b.json'",
            "if os.path.exists(ab_p):",
            "    with open(ab_p) as f:",
            "        ab = json.load(f)",
            "    print(f'- **Ablation rows**: {len(ab)} total, {sum(1 for r in ab if r.get(\"measured_metrics\"))} with metrics')",
            "else:",
            "    print('- **Ablation**: results/beacon_sw/ablation_qwen25_7b.json not yet committed')",
            "",
            "os.makedirs('results/beacon_sw', exist_ok=True)",
            "with open('results/beacon_sw/preprint_audit.md', 'w') as f:",
            "    f.write('\\n'.join(audit_lines) + '\\n')",
            "!PYTHONPATH=. python beacon_sw/plot_results.py",
            "!PYTHONPATH=. pytest tests/ -q",
        ]),
        _md([
            "## Step B — Optional Backup Kaggle GPU Runner (Flip `RUN_BACKUP = True` Only If Covering a Teammate)",
            "Edit `MODEL_KEY`, `TASKS`, `EVAL_SAMPLES`, and `FP16_ONLY` below if stepping in to finish remaining tasks.",
        ]),
        _code([
            *_vram_reset_snippet(),
            "RUN_BACKUP = False",
            "MODEL_KEY = 'qwen-2.5-7b'        # 'qwen-2.5-7b', 'mistral-7b', or 'llama-3_1-8b'",
            "TASKS = 'squad_v2 summarization' # space-separated tasks",
            "EVAL_SAMPLES = 100",
            "FP16_ONLY = True                 # True for ~5-min matched FP16; False for quantized + --compare-fp16",
            "",
            "if RUN_BACKUP:",
            "    flag = '--fp16-only' if FP16_ONLY else '--compare-fp16'",
            "    cmd = f'python scripts/run_gpu_suite.py --device cuda --models {MODEL_KEY} --tasks {TASKS} --eval-samples {EVAL_SAMPLES} {flag}'",
            "    print('Executing:', cmd)",
            "    get_ipython().system(cmd)",
            "else:",
            "    print('RUN_BACKUP=False (skipped). Set RUN_BACKUP=True only when stepping in for a teammate.')",
        ]),
        _download_cell("saarang_audit_outputs", ["results/beacon_sw/preprint_audit.md", "TRACKER.md", "RESULTS_SUMMARY.md", "results/beacon_sw/*.json"]),
    ]

    return specs


def main():
    nb_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "notebooks"))
    os.makedirs(nb_dir, exist_ok=True)
    specs = build_all_notebooks()
    for fname, cells in specs.items():
        nb_data = {
            "cells": cells,
            "metadata": {
                "accelerator": "GPU",
                "colab": {"provenance": []},
                "language_info": {"name": "python"},
            },
            "nbformat": 4,
            "nbformat_minor": 2,
        }
        out_path = os.path.join(nb_dir, fname)
        with open(out_path, "w") as f:
            json.dump(nb_data, f, indent=2)
        print(f"Successfully generated {out_path} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
