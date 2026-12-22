#!/bin/bash -l
# HRM + exact solver + value network on the generalization benchmark, with its two solver-only baselines.
#   CKPT=$HOME/checkpoints/hrm_medium_onpolicy_5.7M_4090_7.3h.pt SPLIT=validation sbatch --export=ALL code/slurm/value_generalization.sbatch
# Stopped early (time limit, out of memory)? Submit the same command again: it continues with the unplayed games.
#SBATCH --job-name=minesweeper-value
#SBATCH --partition=unlimited
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=minesweeper-value-%j.log
set -euo pipefail
export TRAIN_THREADS=1
source "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}/code/slurm/common.sh"
: "${CKPT:?Set CKPT to hrm_medium_onpolicy_5.7M_4090_7.3h.pt}"
SPLIT="${SPLIT:-validation}"
python -c 'import sys; sys.exit(sys.version_info < (3, 10) and "Python 3.10 or newer is needed (int.bit_count)")'
exec python code/play_value_masked.py --release "$RELEASE" --split "$SPLIT" --ckpt "$CKPT" --device cuda \
    --players greedy,two_step,value --workers "${WORKERS:-8}" --cells "${CELLS:-250000}" \
    --out "${EVAL_OUT:-$PROJECT_ROOT/runs/value_$SPLIT}"
