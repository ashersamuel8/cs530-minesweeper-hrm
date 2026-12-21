# Generalization to unseen boards: protocol, CSP baseline and trainer

The project's research questions Q4 and Q5 (how the models play board shapes, sizes and mine densities they never
trained on, and whether extra training on varied boards helps) use the work in this folder. The plan for them is in
[`../PLAN.md`](../PLAN.md); the main results (standard boards, HRM vs TRM, speed) are in
[`../3_code_and_results/REPORT.md`](../3_code_and_results/REPORT.md).

## Current state (December 21, 2026)

- **Code:** the agent (environment, HRM, TRM, propagation net and every strategy) is the main project's
  [`../3_code_and_results/code/`](../3_code_and_results/code/), which now plays boards of any shape.
  [`code/train_masked.py`](code/train_masked.py) imports it through `code/agent_code.py`, trains any architecture on
  the frozen release, warm-starts from rectangle-trained checkpoints, and evaluates them zero-shot.
- **Labels:** anything that saw rectangular training boards is recorded as `protocol_conforming: false`, because those
  boards include the held-out ~20.5% density ([`PROTOCOL.md`](code/random_boards/PROTOCOL.md)). Fresh runs on the
  varied-board sampler stay conforming.
- **Results:** CSP only (sections 1 and 2). No neural model has been trained or evaluated here yet beyond smoke tests.
- **Cluster:** [`code/slurm/`](code/slurm/README.md). Rebuild the transfer bundle with `code/tools/package_masked.py`.

Sections 1-3 below record what was built on November 20, 2026. Where they and the list above differ, the list is
current.

## 1. Random masked-board CSP development benchmark (November 20, 2026)

A baseline covering rectangular and irregular connected boards.

- Generator and reproduction instructions: [`code/random_boards/README.md`](code/random_boards/README.md).
- Frozen development manifest: [`results/07_random_boards/development_v1/manifest.json`](results/07_random_boards/development_v1/manifest.json).
- Shape previews: [`preview.html`](results/07_random_boards/development_v1/preview.html).
- Smoke benchmark: [`csp_smoke/report.md`](results/07_random_boards/csp_smoke/report.md).
- Full benchmark: [`csp_full/report.md`](results/07_random_boards/csp_full/report.md).

The manifest contains 960 distinct masks and 24,000 saved mine placements,
balanced across 3 playable-cell-count groups, 4 density modes and 4 generation
methods. Bounding dimensions are 5–50, masks have at least 20 playable cells and
30% occupancy, and all masks are four-neighbor connected. Gameplay uses
eight-neighbor clues, automatic zero expansion and a fixed safe opening.

The original Studholme CSP is adapted to omit absent cells from constraints,
unknown counts and actions. The solver is otherwise retained. Tests verify
independent clue/flood behavior, reproducibility, manifest integrity and paired
rectangular agreement with the unmodified solver. All eight tests passed.

The smoke run completed 96 games without errors or timeouts. The full run won
9,307 of 24,000 games (38.78%), with 14,693 mine losses, zero errors, zero
timeouts and zero invalid-cell actions. The per-game wall-clock limit was
10 seconds. Mean measured wall time was 0.286 ms, p99 1.259 ms and maximum
444.136 ms; these include board construction/protocol overhead but exclude JVM
startup. Timing is specific to this local run.

| Actual mine-density mode | Games | CSP wins |
|---|---:|---:|
| Easy: 5%–<12% | 6,000 | 80.77% |
| Medium: 12%–<18% | 6,000 | 53.43% |
| Hard: 18%–<24% | 6,000 | 18.67% |
| Extreme: 24%–30% | 6,000 | 2.25% |

These are results for the explicitly sampled development distribution, not a
claim about all connected boards. Twenty-five placements share each mask;
game-level Wilson confidence intervals in the JSON reports are descriptive and
do not capture uncertainty over new shape distributions. A final held-out
configuration split remains to be defined before neural training.


## 2. Frozen generalization protocol and CSP baseline (November 20, 2026)

Implemented separate dynamic training, frozen validation (2,400 games), and 18 held-out test suites (24,000 games). The protocol reserves interior dimensions 17/23/31, extrapolated dimensions 41–50, interior densities 19–<21%, extrapolated densities 27–30%, and the carving generator. Irregular masks are excluded across splits under rotation/reflection; full rectangles have the documented geometry exception with placement exclusion.

All 14 tests and per-board acceptance passed; manifests are hash-sealed. CSP smoke tests passed before full baselines. Full validation: 1,093/2,400 wins (45.54%). Full test: 5,371/24,000 wins (22.38%). No errors, timeouts or invalid-cell actions. These overall rates reflect the new sampling protocol and are not directly comparable with the old development distribution.

See [baseline results](results/08_generalization_v1/BASELINE.md) and [implementation protocol](code/random_boards/PROTOCOL.md). Primary neural runs require fresh or compliant pretraining, because existing checkpoints saw the new held-out density band.


## 3. Masked HRM/TRM trainer and Rutgers Slurm preparation (November 20, 2026)

Added playable-mask support to observations, actions, zero expansion, frontier detection, latent states, residual convolutions and global summary pooling. Masked/padded cells are excluded from the supervised loss. Legacy rectangular calls remain supported.

The new `code/train_masked.py` connects the frozen training sampler to both architectures. Defaults are HRM 5,667,649 parameters and TRM 5,796,481 parameters, with validation-only EMA checkpoint selection. Checkpoints retain sampler, pool, recurrent state, optimizer, scaler and RNG states; interrupted/resumed CPU training was bit-identical in tests. Held-out evaluation requires a matching predeclared checkpoint/release/settings registration.

All 20 tests passed, including the prior generator/CSP protocol tests. Tiny HRM and TRM CPU smoke runs each completed eight updates with finite losses. See [local test evidence](results/09_masked_training_smoke/tests.log). These are correctness runs, not trained performance results.

Rutgers scripts in [code/slurm](code/slurm/README.md) prepare a GPU smoke test, a resumable 10,000-update pilot and full validation. They request one GPU and omit explicit CPU allocation flags, following the actual Rutgers account behavior. No remote training job was submitted, and CUDA execution/VRAM fit of the new trainer still requires the iLab smoke job.
