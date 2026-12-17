#!/bin/bash -l
#SBATCH --job-name=minesweeper-smoke
#SBATCH --partition=unlimited
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=minesweeper-smoke-%j.log
set -euo pipefail
source "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}/code/slurm/common.sh"
RUN_ROOT="${RUN_ROOT:-$PROJECT_ROOT/runs/smoke-${SLURM_JOB_ID:-manual}}"
for ARCH in hrm trm; do
    python code/train_masked.py train --release "$RELEASE" --arch "$ARCH" \
        --d 16 --blocks 1 --batch-size 2 --updates 8 --segments 2 \
        --validation-games 12 --validate-every 4 --save-every 4 --log-every 2 \
        --threads "$OMP_NUM_THREADS" --device cuda --out "$RUN_ROOT/$ARCH"
done
