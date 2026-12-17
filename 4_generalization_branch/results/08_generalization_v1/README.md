# Frozen generalization release v1

This release separates dynamically sampled training, validation for model
selection, and a final test for configuration generalization. The original
24,000-game development benchmark remains unchanged in `../07_random_boards`.

## Artifacts

- `release.json`: exact protocol identity, seed, source and registry hashes.
- `sources/`: generator/protocol source snapshots.
- `validation/`: 120 mask entries, 20 placements each, **2,400 games**.
- `test/`: 1,200 mask entries, 20 placements each, **24,000 games in 18 suites**.
- `development_registry.json`: exclusions from the previous development set.
- `training_exclusions.json`: complete evaluation geometry/placement registry.
- `acceptance.json`: acceptance results (created only after validation passes).
- `FROZEN.json`: tamper-evident acceptance seal (created only after acceptance).
- `unit_tests.log`: tests of generator, gameplay integration and split logic.
- `validation/preview.html`, `test/preview.html`: playable-mask previews.

Training dimensions are 5–40 except 17, 23 and 31. Actual densities are
[5%,19%) or [21%,27%). Only rectangle, connected-growth and structured methods
are used. The dynamic sampler excludes all saved evaluation irregular masks
under rotation/reflection and all saved rectangular placements. It has balanced
stratum cycles and reproducible/resumable RNG state. It is not yet wired into
the old rectangular HRM/TRM trainer.

Final-test axes are familiar/interior/extrapolated dimensions,
familiar/[19%,21%)/[27%,30%] density, and familiar methods/carving. There are
2,400 games for the familiar baseline and each single-axis shift, and 800 for
each multiple-axis shift. This is 15,200 familiar-method and 8,800 carving
games. Mixed interior/extrapolated dimensions such as 17×45 are excluded.

The density thresholds use actual mine count divided by playable cells. Common
geometry/gameplay rules still require tight 5–50 bounding dimensions,
four-neighbor connectivity, at least 20 playable cells, 30% occupancy,
eight-neighbor clues, automatic zero expansion and a fixed safe first click.

See [the implementation protocol](../../code/random_boards/PROTOCOL.md) for
the complete allocation, leakage policy, infeasibility handling, command-line
usage, acceptance and interpretation rules.

## Interpretation

Only CSP is evaluated at this stage. Running this fixed baseline on the test
set is authorized; no neural checkpoint has been selected or tested here.
Numerical neural success/runtime targets must be agreed before neural
experiments. Neural checkpoints and inference/search settings must be chosen
using validation only and registered before final evaluation. Test-driven
changes start a new research cycle and require a new untouched test release
for fresh confirmation.

Pretraining must obey the split as well. Existing HRM/TRM checkpoints saw
approximately 20.5–20.6% mine densities, which are now held out. Use fresh
initialization (or audited compliant pretraining) for the primary generalization
experiments. Old checkpoints can only be labeled historical/nonconforming
comparisons for this protocol.

This release's allocation differs from the old development benchmark, so their
overall CSP win rates are not a controlled comparison. Prefer the 18 separate
suite results. Report mask-clustered uncertainty and note that full rectangles
are the explicit geometry-sharing exception.
