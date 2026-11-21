#!/usr/bin/env bash
# ==============================================================================
# BEACON-SW: Self-Contained GPU Runner Script
# Usage:
#   chmod +x run_gpu.sh
#   ./run_gpu.sh             # Full GPU execution on all models
#   ./run_gpu.sh --dry-run   # Quick CPU test on synthetic model
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "================================================================="
echo "                BEACON-SW REMOTE GPU RUNNER                     "
echo "================================================================="

# Detect Python environment
if [ -d ".venv" ]; then
    PYTHON=".venv/bin/python"
elif command -v python3 &>/dev/null; then
    PYTHON="python3"
else
    PYTHON="python"
fi

echo "Using Python: $($PYTHON --version 2>&1)"

# Check CUDA
if command -v nvidia-smi &>/dev/null; then
    echo "CUDA GPU detected:"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
    echo "Warning: No NVIDIA GPU detected. Use --dry-run for local CPU simulation."
fi

# Run suite
$PYTHON scripts/run_gpu_suite.py "$@"

echo "================================================================="
echo "Execution finished successfully. Results saved in results/beacon_sw/"
echo "================================================================="
