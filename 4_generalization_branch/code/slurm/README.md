# Masked HRM/TRM training on Rutgers iLab

This is a **supervised mine-prediction baseline**, not PPO/DQN/search. Both
architectures now accept arbitrary playable masks, variable dimensions and
per-board mine counts. Missing cells and padding are excluded from observations,
actions, flood expansion, loss, recurrent states and spatial summary pooling.
Intermediate convolution activations are masked to avoid crossing a hole via
an absent hidden cell. Historical rectangular calls/checkpoints retain their
parameter names and unmasked execution path.

The new `code/train_masked.py` uses the frozen `TrainingSampler`, fresh model
initialization (or `--init`, labelled nonconforming), carried recurrent state, frontier-weighted BCE, one optimizer
update per refinement segment, EMA, validation-only checkpoint selection and
atomic full-state checkpoints. The models, environment and strategies come from the
main agent code in `../3_code_and_results/code/` (imported via `code/agent_code.py`;
`tools/package_masked.py` bundles it as `agent_code/`). Its `minesweeper_rm.py train`
is the rectangular experiment; use the **new entry point** here.

Training defaults: HRM 192 channels/4 blocks; TRM 384 channels/2 blocks; batch 8;
2 refinement segments; AdamW LR 3e-4; 10,000 updates; oracle-generated safe
trajectories (`--p-agent 0`). Each generated board is capped at 64 training
moves before replacement. Optional agent-driven state collection still uses
supervised mine labels, not an RL objective. All training tensors use a 40×40
canvas, while validation batches use their maximum dimensions. The per-cell
mine-density input assumes the total mine count is known.

The validation default is a **fixed balanced 144-game subset**, used for pilot
checkpoint selection. `--validation-games 0` selects on the full 2,400-game
validation set. Subset IDs, source hashes, architecture, settings and device
information are recorded in `run.json`. Do not interpret a short pilot as a
final research result; numerical success targets and the final training budget
remain to be agreed.

## Transfer from the Mac

The prepared bundle includes code (with the main agent code in `agent_code/`),
the frozen release and CSP source archive. Rectangle-trained checkpoints are not
bundled: copy the one a run needs separately (e.g. `scp` it to `~/checkpoints/`).
Runs that use one are labelled nonconforming, since those boards include the
held-out density band.

```sh
# In a LOCAL Mac terminal, from the project folder (ILAB_NETID/ILAB_HOST come from the
# repo's .env; see .env.example):
set -a; source ../.env; set +a
scp dist/minesweeper_masked_ilab.tar.gz "$ILAB_NETID@$ILAB_HOST:~/"

# In the Rutgers SSH terminal:
tar -xzf ~/minesweeper_masked_ilab.tar.gz -C ~/
cd ~/minesweeper_masked
source ~/venvs/minesweeper/bin/activate
python -m pip install -r code/requirements-training.txt
```

Do not overwrite an actively used project directory with a new bundle. Use a
separate directory for a changed source version. Dependency installation can
be skipped when the existing environment already satisfies these versions.

## First run: GPU smoke test

From the **project root** on iLab:

```sh
sbatch code/slurm/smoke.sbatch
squeue -u "$USER"
```

Read `minesweeper-smoke-JOBID.log`. It first checks a real CUDA matrix
calculation, then performs eight optimizer updates for **each architecture**,
using tiny models and a small validation subset. Outputs go under
`runs/smoke-JOBID/`. Require both summaries to say `complete: true` and finite
loss before launching a pilot. These tiny models are correctness checks only.

## Pilot training

```sh
# Defaults: one GPU, 32 GB system RAM, six-hour wall limit, 10,000 updates.
sbatch code/slurm/train.sbatch

# Separate TRM pilot; do not compare tiny smoke models with these defaults.
sbatch --export=ALL,ARCH=trm code/slurm/train.sbatch

# Example full-validation pilot settings, declared before launch:
sbatch --export=ALL,ARCH=hrm,VALIDATION_GAMES=0,RUN_DIR="$HOME/minesweeper_masked/runs/hrm-fullval-seed0" \
  code/slurm/train.sbatch

# Other architectures and options of the main agent code go in EXTRA_ARGS:
sbatch --export=ALL,ARCH=hrm,EXTRA_ARGS="--h-scale 2 --full-grad",RUN_DIR="$HOME/minesweeper_masked/runs/hrm-ms2" \
  code/slurm/train.sbatch
sbatch --export=ALL,ARCH=prop,EXTRA_ARGS="--iters 30 --iters-min 10",RUN_DIR="$HOME/minesweeper_masked/runs/prop" \
  code/slurm/train.sbatch

# Warm start from a rectangle-trained minesweeper_rm.py checkpoint (labelled protocol_conforming=false: those
# boards include the held-out ~20.5% density). Leave ARCH, CHANNELS and BLOCKS unset.
sbatch --export=ALL,INIT="$HOME/checkpoints/hrm_medium_5.7M_kaggle_5h.pt",RUN_DIR="$HOME/minesweeper_masked/runs/hrm-medium-ft" \
  code/slurm/train.sbatch
```

`validation.sbatch` (and `train_masked.py eval`/`register`) also accept a rectangle-trained `minesweeper_rm.py`
checkpoint as `CKPT`, for zero-shot results; every record it writes says `protocol_conforming: false`.

No explicit CPU resource flags are submitted: the live Rutgers scheduler
rejected them. `TRAIN_THREADS` only controls Python/BLAS threads. The scripts
request `--partition=unlimited --gres=gpu:1`, matching the successful interactive
allocation. `PROJECT_ROOT`, `VENV_PATH`, `RELEASE`, `RUN_DIR`, `ARCH`, `SEED`,
`UPDATES`, `BATCH_SIZE`, `CHANNELS`, `BLOCKS`, `LR`, `VALIDATION_GAMES`,
`VALIDATE_EVERY`, `SAVE_EVERY`, `INIT` and `EXTRA_ARGS` can be supplied through exported environment
variables. Start with batch 8; if the GPU smoke/pilot reports OOM, start a new
run with a smaller batch. VRAM fit/throughput on the A4500 needs the remote
smoke/pilot; it has not been measured locally.

Files: `latest.pt` contains model, EMA, optimizer, scaler, pool observations,
latent states, sampler and Python/Torch/CUDA RNG states; `best.pt` contains the
EMA weights selected by validation. `summary.json` records whether the update
budget completed. No final test is run automatically.

The trainer handles SIGTERM/SIGINT/SIGUSR1 by saving after the current move.
`B:USR1@120` targets the batch process before its time limit; `exec python`
makes that process the trainer. Re-submit the **same** script/settings/run
directory to resume. Changed budgets, hyperparameters or source hashes are
rejected; continuation with a new schedule is not implemented. Abrupt SIGKILL
can lose work since the latest periodic save. A stopped job may exit cleanly
with `complete: false`; inspect the summary, not just the Slurm exit status.

## Full validation after the pilot

```sh
sbatch --export=ALL,CKPT="$HOME/minesweeper_masked/runs/hrm-masked-seed0/best.pt" \
  code/slurm/validation.sbatch
```

## Locked held-out evaluation (later)

Choose the checkpoint and inference settings using validation only. Register
them before a held-out evaluation:

```sh
PYTHONPATH=code python code/train_masked.py register \
  --release results/08_generalization_v1 \
  --ckpt runs/hrm-masked-seed0/best.pt --batch-size 8 \
  --out runs/hrm-masked-seed0/registration.json --note 'Settings chosen on validation'
```

Inside a separately allocated GPU job, run `eval --split test --games 0` with
the same checkpoint/batch size and `--registration` pointing to that file.
There is deliberately no automatic held-out submission script. Evaluation
checks the registration's checkpoint/release hashes and inference settings.
All 24,000 held-out games must be evaluated. Output includes per-game outcomes,
all 18 suite summaries and mask-clustered bootstrap intervals. Timing is
amortized batched throughput, not single-game latency.

## Local checks

```sh
PYTHONPATH=code python -m unittest test_masked_training -v
bash -n code/slurm/common.sh code/slurm/smoke.sbatch \
  code/slurm/train.sbatch code/slurm/validation.sbatch
```

Tests check independent gameplay agreement, hidden-information masking,
zero invalid-action/loss gradients, padding invariance, finite gradients for
both architectures, legacy rectangular compatibility, actual tiny training,
bit-identical interrupted/resumed CPU training and the held-out registration
guard. GPU/mixed-precision execution is checked by the remote smoke job.

References: [Rutgers scheduler](https://resources.cs.rutgers.edu/docs/scheduler-for-gpu-jobs/)
and [Slurm signal semantics](https://slurm.schedmd.com/sbatch.html#OPT_signal).
The live CPU-allocation rejection takes precedence over older examples in
the Rutgers documentation.
