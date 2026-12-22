# HRM + exact solver + value network on the generalization benchmark

Sachan's value-network system (`3_code_and_results/learned_guessing`), run without further training on the benchmark in
`../08_generalization_v1`. The code is `code/play_value_masked.py`.

**This system uses an exact solver during play.** Do not compare it with the HRM alone as if both were plain networks.

## Validation (2,400 games, 120 board layouts)

| Player | Win rate | Value network minus this player (95% interval) |
|---|---:|---:|
| HRM-Medium alone | 23.8% | +25.6 (20.8 to 30.8) |
| CSP solver | 45.5% | +3.8 (2.1 to 5.6) |
| Exact solver, lowest-risk guess (`greedy`) | 46.5% | +2.8 (0.9 to 4.8) |
| Exact solver, two-click rule without learning (`two_step`) | 48.5% | +0.8 (-0.5 to 2.2) |
| **Exact solver + value network (`value`)** | **49.3%** | |

Differences are in percentage points, paired by game. Intervals resample whole board layouts. The network's lead over the
two-click rule is not significant.

## Held-out test

Not finished when this was written. `test_registration.json` holds the settings, saved before any test game was played.

## Files

- `validation/`: every game of the three solver-based players, the run settings and a summary.
- `hrm_alone/`: HRM-Medium without a solver, on validation and on the held-out test. The report uses these test results.
- The CSP solver's games are in `../08_generalization_v1/csp_validation_full` and `csp_test_full`.

## Run it

`code/slurm/value_generalization.sbatch` runs all three players. Submitting it again continues a stopped run. The tests are
in `code/test_value_masked.py`.
