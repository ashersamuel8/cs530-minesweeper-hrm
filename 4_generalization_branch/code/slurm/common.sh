#!/bin/bash
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT_ROOT"
VENV_PATH="${VENV_PATH:-$HOME/venvs/minesweeper}"
source "$VENV_PATH/bin/activate"
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${TRAIN_THREADS:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1
RELEASE="${RELEASE:-$PROJECT_ROOT/results/08_generalization_v1}"
python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable: run with sbatch/srun and request one GPU")
x=torch.randn(64,64,device="cuda")
print("PyTorch",torch.__version__,"GPU",torch.cuda.get_device_name(0),"GPU check",(x@x).mean().item())
PY
