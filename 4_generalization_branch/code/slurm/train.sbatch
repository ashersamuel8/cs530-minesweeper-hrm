#!/bin/bash -l
#SBATCH --job-name=minesweeper-train
#SBATCH --partition=unlimited
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --output=minesweeper-train-%j.log
set -euo pipefail
source "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}/code/slurm/common.sh"
ARCH="${ARCH:-hrm}"
SEED="${SEED:-0}"
UPDATES="${UPDATES:-10000}"
BATCH_SIZE="${BATCH_SIZE:-8}"
RUN_DIR="${RUN_DIR:-$PROJECT_ROOT/runs/${ARCH}-masked-seed${SEED}}"
model=(--arch "$ARCH")
# INIT: warm start from a checkpoint (its architecture is used, so ARCH/CHANNELS/BLOCKS must stay unset); the run is
# labelled nonconforming if the checkpoint is rectangle-trained. EXTRA_ARGS: any other train_masked.py options.
if [[ -n "${INIT:-}" ]]; then model=(--init "$INIT"); fi
extra=()
if [[ -n "${EXTRA_ARGS:-}" ]]; then read -r -a extra <<< "$EXTRA_ARGS"; fi
if [[ -n "${CHANNELS:-}" ]]; then extra+=(--d "$CHANNELS"); fi
if [[ -n "${BLOCKS:-}" ]]; then extra+=(--blocks "$BLOCKS"); fi
# No CPU resource request: Rutgers rejects explicit CPU allocation flags.
# Python receives the signal directly; it saves at a completed move boundary.
exec python code/train_masked.py train --release "$RELEASE" "${model[@]}" \
    --updates "$UPDATES" --seed "$SEED" --batch-size "$BATCH_SIZE" \
    --lr "${LR:-0.0003}" --validation-games "${VALIDATION_GAMES:-144}" \
    --validate-every "${VALIDATE_EVERY:-1000}" --save-every "${SAVE_EVERY:-200}" \
    --threads "$OMP_NUM_THREADS" --device cuda --resume --out "$RUN_DIR" "${extra[@]}"
