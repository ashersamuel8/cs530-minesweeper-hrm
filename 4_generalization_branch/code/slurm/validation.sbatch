#!/bin/bash -l
#SBATCH --job-name=minesweeper-val
#SBATCH --partition=unlimited
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=minesweeper-validation-%j.log
set -euo pipefail
source "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}/code/slurm/common.sh"
: "${CKPT:?Set CKPT to a masked-training best.pt or a minesweeper_rm.py checkpoint (labelled nonconforming)}"
EVAL_OUT="${EVAL_OUT:-$PROJECT_ROOT/runs/validation-${SLURM_JOB_ID:-manual}}"
exec python code/train_masked.py eval --release "$RELEASE" --ckpt "$CKPT" \
    --split validation --games 0 --batch-size "${BATCH_SIZE:-8}" --device cuda \
    --threads "$OMP_NUM_THREADS" --out "$EVAL_OUT"
