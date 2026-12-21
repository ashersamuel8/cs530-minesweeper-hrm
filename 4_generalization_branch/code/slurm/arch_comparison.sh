#!/bin/bash
# PLAN.md step 1 (Q1, Q2): the architecture comparison on standard boards. Every arm has about 5.7M parameters
# (except ff_deep, the depth-matched feed-forward baseline) and the same budget (MINUTES, default 360), learning rate, seed and GPU type. Run from the project root on iLab:
#   bash code/slurm/arch_comparison.sh            (all arms)
#   bash code/slurm/arch_comparison.sh hrm trm    (some arms)
set -euo pipefail
declare -A ARMS=(
  [hrm]="--arch hrm --d 192 --blocks 4"                                   # HRM medium, 5.67M
  [trm]="--arch trm --d 384 --blocks 2"                                   # TRM, 5.80M
  [hrm_fullgrad]="--arch hrm --d 192 --blocks 4 --full_grad"              # E1a: HRM with TRM-style gradients
  [hrm_ms2]="--arch hrm --d 192 --blocks 4 --h_scale 2"                   # E1b: multi-scale HRM
  [hrm_ms_ctl]="--arch hrm --d 192 --blocks 4 --h_scale 1 --head_reads_l 1"   # its control (same head)
  [trm_ms2]="--arch trm --d 384 --blocks 2 --z_scale 2"                   # E1b: multi-scale TRM
  [trm_ms_ctl]="--arch trm --d 384 --blocks 2 --z_scale 1 --y_input 1"    # its control
  [prop]="--arch prop --d 528 --blocks 1"                                 # E2c: propagation net, 5.63M
  [ff]="--arch ff --d 192 --blocks 8"                                     # E2a: no recursion, same parameters (5.67M)
  [ff_deep]="--arch ff --d 192 --blocks 48"                               # E2a: no recursion, same depth (33.7M)
)
names=("$@"); [[ ${#names[@]} -eq 0 ]] && names=(hrm trm hrm_fullgrad hrm_ms2 hrm_ms_ctl trm_ms2 trm_ms_ctl prop ff ff_deep)
for n in "${names[@]}"; do
  [[ -n "${ARMS[$n]:-}" ]] || { echo "unknown arm $n" >&2; exit 1; }
  NAME="$n" ARGS="${ARMS[$n]}" sbatch --job-name="ms-$n" --export=ALL code/slurm/standard_train.sbatch
done
