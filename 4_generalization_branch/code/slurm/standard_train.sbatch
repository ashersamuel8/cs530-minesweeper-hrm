#!/bin/bash -l
#SBATCH --job-name=minesweeper-std
#SBATCH --partition=unlimited
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=minesweeper-std-%x-%j.log
# Standard (rectangular) boards: the main agent's own trainer, agent_code/minesweeper_rm.py train.
# NAME: run name. ARGS: the architecture options. MINUTES: training budget, evaluation time not included.
# The wall limit leaves ~2 h over a 6-h budget for learning-curve points (every EVAL_EVERY minutes) and the final
# evaluation. Resubmitting the same NAME continues from its last saved state (--resume).
set -euo pipefail
source "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}/code/slurm/common.sh"
: "${NAME:?Set NAME}"
read -r -a args <<< "${ARGS:-}"
OUT="${OUT:-$PROJECT_ROOT/runs/standard}"
mkdir -p "$OUT"
exec python agent_code/minesweeper_rm.py train --name "$NAME" --out "$OUT" --resume \
    --minutes "${MINUTES:-360}" --eval_every "${EVAL_EVERY:-30}" --lr "${LR:-6e-4}" --seed "${SEED:-0}" "${args[@]}"
