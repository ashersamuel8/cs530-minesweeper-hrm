# Generalization protocol v1

This extends the original development benchmark without changing its files.
The frozen release is `results/08_generalization_v1/`. The legacy HRM/TRM
rectangular training loop is unchanged; the new sampler is a Python API ready
for the later masked-environment integration.

## Splits

Training and validation dimensions are 5–40 excluding 17, 23 and 31. Their
actual mine densities are [5%,19%) or [21%,27%). Shape methods are rectangle,
connected growth and structured (ellipse/cross/L/ring). Connected carving is
never used for training or validation. Geometry rules, openings and density
modes remain those in README.md.

Validation has 120 mask entries × 20 placements = 2,400 games.

Test dimensions have three regimes:

- familiar: both dimensions in the training set;
- interior: both 5–40 and at least one is 17, 23 or 31;
- extrapolation: at least one is 41–50, neither is 17, 23 or 31.

Mixed cases such as 17×45 are outside this version. Test density regimes are
familiar (the training ranges), interior [19%,21%), and extrapolation [27%,30%].
Test shapes are familiar methods or carving. All interval membership uses
integer comparisons of mine count and playable count, not rounded percentages.

The 3×3×2 product has 18 suites. Familiar/familiar/familiar and the five
single-shift suites each receive 120 mask entries. Each of the twelve
multiple-shift suites receives 40 entries. At 20 placements per entry this is
24,000 test games: 15,200 familiar-method games and 8,800 carving games.

Within each suite, counts are balanced across feasible playable-size ×
density-mode × method cells. Seeded deterministic remainder allocation makes
counts differ by at most one. Interior density permits only hard; extrapolated
density permits only extreme. Impossible cells have recorded mathematical
reasons. Remaining cells must produce real valid witnesses; 5,000 failed
attempts abort generation, never trigger a false infeasibility declaration or
silent rule relaxation. Dimension proposals are conditioned on size regime;
the final cropped dimensions are checked again.

## Leakage policy

Geometry signatures canonicalize the eight rotations/reflections, including
swapped bounding dimensions. Irregular geometry cannot repeat between
validation and test or within the new evaluation release; the builder also
excludes old development irregular masks from new evaluation masks. Training
excludes the union of all three evaluation sources. Geometry exclusion ignores
the opening, making it conservative.

Full rectangles are the explicit exception: geometry may repeat. Rectangle
mine placements are also canonicalized under rotations/reflections and are
excluded across mask entries and splits, including old development placements.
Independent placements may coincide *within* one entry; they are not filtered
against one another. Registry logic classifies a rectangle by its full mask,
not by the generator method's label.

The training sampler cycles through a shuffled list of all 36 feasible
size/mode/method cells, giving exact balance over complete cycles. It samples
fresh masks and placements, rejects reserved evaluation geometry/boards and
records generation/placement seeds. `state_dict()` / `load_state_dict()` retain
the pending cycle, RNG state, sample index and release hash. Repeated training
boards are allowed; training is not a finite frozen dataset.

## Reproduce

Run from the project root with Python and a JDK:

```sh
PYTHONPATH=code python3 -m unittest \
  random_boards.test_protocol random_boards.test_random_boards -v
PYTHONPATH=code python3 -m random_boards.protocol build \
  --out results/08_generalization_v1 \
  --development results/07_random_boards/development_v1 --seed 20261121
PYTHONPATH=code python3 -m random_boards.acceptance \
  --release results/08_generalization_v1
PYTHONPATH=code python3 -m random_boards.protocol sample \
  --release results/08_generalization_v1 --seed 42 --count 360 \
  --out /tmp/training_samples.jsonl
PYTHONPATH=code python3 -m random_boards.benchmark \
  --manifest results/08_generalization_v1/test \
  --out results/08_generalization_v1/csp_test_smoke --smoke
PYTHONPATH=code python3 -m random_boards.benchmark \
  --manifest results/08_generalization_v1/test \
  --out results/08_generalization_v1/csp_test_full
```

Run validation smoke/full similarly using `validation` instead of `test` and
different output paths. Smoke selects one mask and two placements per occupied
suite/size/mode/method cell, explicitly including the suite key. Full evaluation
uses the same 10-second per-game process deadline as the development baseline.

API:

```python
from random_boards.protocol import TrainingSampler
sampler = TrainingSampler("results/08_generalization_v1", seed=42)
configuration, game = sampler.sample()
state = sampler.state_dict()  # JSON-serializable; restore into same-seed sampler
```

## Acceptance and immutability

`acceptance.json` records hash validation, exact suite counts/quotas,
infeasibility declarations, independent geometry checks, shape and placement
seed replay, D4 leakage audit, registry completeness, independent Java/Python
clues and opening expansion for **every** evaluation game, action-sequence
fixtures and balanced/resumable training-sampler checks. Generator and protocol
source snapshots and hashes are saved with the release.

Only successful acceptance creates `FROZEN.json`. It seals the release rules,
acceptance report, split manifests, actual masks/placements and exclusion
registries with SHA-256 hashes. The sampler and benchmark verify the seal
before use. Frozen artifacts are immutable by convention and tamper-evident;
this is not OS access control. New versions require new directories. Derived
CSP reports can be added without modifying sealed data.

## Using the results

CSP is a fixed baseline and may run on validation and test now. Before neural
training, agree on numerical performance/runtime targets using CSP results.
Select checkpoints, thresholds, reasoning passes, search budgets and other
settings using training/validation only. Record them before neural final-test
evaluation; do not retrospectively pick the best test checkpoint.

This restriction also applies to pretraining. Primary protocol-conforming runs
must start fresh or use pretraining whose entire configuration distribution
obeys the same exclusions. Existing HRM/TRM checkpoints were trained on
15×13/40 and 30×16/99 boards (about 20.5–20.6% density), inside the new interior
density holdout. They may be evaluated as explicitly nonconforming historical
baselines, but cannot be warm starts for a claim that 19–21% density was unseen.

Report all 18 suites separately, including win/completion rates, inference
cost and the gap to CSP. Mask-clustered bootstrap intervals resample complete
mask entries within each suite (1,000 replicates); game-level Wilson intervals
are secondary. Rectangle entries sharing geometry are an explicit exception
and should be considered when interpreting uncertainty. The overall average
does not replace suite-level results. Once final results guide a modification,
that release becomes diagnostic for that next cycle; a new untouched test
release is needed for fresh confirmation. No numerical success targets or
neural algorithm/compute budget are fixed by this implementation.
