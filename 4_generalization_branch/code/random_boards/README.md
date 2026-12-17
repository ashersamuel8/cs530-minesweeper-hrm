# Random masked boards and CSP baseline

The subsequent training/validation/held-out protocol is documented in
[PROTOCOL.md](PROTOCOL.md). Its release is separate from this development data.

This milestone creates a **development** benchmark. No neural training or
search changes are made. The first project folder is the implementation root;
the second archive is unchanged.

## Rules and sampling

- Tight bounding box: width and height 5–50, inclusive. At least 20 playable
  cells, at least 30% occupancy, four-neighbor-connected mask. Holes and narrow
  regions are permitted; disconnected islands are not.
- Gameplay uses eight immediately adjacent grid positions. Missing cells have
  no mines and no actions. Zero clues automatically expand through playable
  neighbors. Winning requires revealing all safe playable cells.
- Opening: leftmost playable cell of the top occupied row (`min(mask)` in
  row-major indexing). Uniform mine placement excludes this cell; there is no
  guarantee of a zero opening and no filtering for deduction-only solvability.
- Size groups by playable count: small 20–225, medium 226–900, large 901–2500.
- Density modes: easy [5%,12%), medium [12%,18%), hard [18%,24%), extreme
  [24%,30%]. Mine counts are sampled uniformly from valid integers in the mode.
  These are parameter labels, not measured difficulty guarantees.
- Balance all 12 size/density groups and all four shape methods. Methods:
  rectangle, connected growth, connected carving, and randomly varied
  structured shapes (ellipse/cross/L/ring, with reflections). Dimension proposals
  are uniform over feasible ordered width/height pairs. Growth/carving sample
  target cell counts; structured generators use their own thickness parameters.
  Masks are cropped and rejected if invalid. This is **not** a uniform
  distribution over all connected shapes or final bounding dimensions.
- Geometry is unique across the manifest. Each of 48 strata gets 20 masks;
  each mask has one sampled mine count and 25 independent placements. The full
  experiment therefore has 960 masks and 24,000 games. Placements can repeat by
  chance, particularly on tiny boards; they are not rejection-filtered.

## Run from the project root

Requires Python 3.9+ and a JDK (validated here with Java 21). No Python packages
are required for generation, tests, HTML previews, or benchmarking.

```sh
PYTHONPATH=code python3 -m unittest random_boards.test_random_boards -v
PYTHONPATH=code python3 -m random_boards.generator \
  --out results/07_random_boards/development_v1 \
  --per-stratum 20 --placements 25 --seed 20261120
PYTHONPATH=code python3 -m random_boards.benchmark \
  --manifest results/07_random_boards/development_v1 \
  --out results/07_random_boards/csp_smoke --smoke
PYTHONPATH=code python3 -m random_boards.benchmark \
  --manifest results/07_random_boards/development_v1 \
  --out results/07_random_boards/csp_full
```

Generation refuses to overwrite an existing manifest. Benchmarking resumes
completed game records when its run metadata matches. Use a new output directory
after changing the solver, manifest, or deadline. Smoke evaluation takes the
first mask in each stratum and its first two placements (96 games for the full
manifest). It is a correctness/runtime gate, not a performance estimate.

For an explicit board, import `random_boards.generator.explicit_configuration`:
`explicit_configuration(8, 8, 10)` creates a rectangle; supplying a set of
row-major playable indices as `mask=` creates an irregular board. The same
validation and density categorization apply.

## Files and reproducibility

- `configs.jsonl`: dimensions, explicit mask, size/mode/method/subtype, playable
  count, occupancy, aspect ratio, opening, mine count, actual density and seeds.
- `games.jsonl`: configuration ID, explicit mine positions, board and solver
  seeds. The actual saved positions are authoritative for cross-language replay.
- `manifest.json`: version, sampling counts, rejection statistics, seed and
  SHA-256 hashes. Loading verifies hashes, geometry and every placement.
- `preview.html`: standalone SVG contact sheet of representative masks.
- Benchmark `run.json`, `games.jsonl`, `summary.json`, `report.md`: solver/source
  identity, per-game outcomes and timing, aggregate and stratified reports.

The final held-out test manifest is deliberately **not defined yet**. Before
neural training, specify excluded dimension pairs, density bands and shape
methods, plus a separate final manifest. Different placement seeds alone do
not establish configuration generalization.

## CSP adaptation

The original Studholme PGMS solver is in
`third_party/PGMS-CSPStrategy.tar.gz` (GPL v2 or later). The archive is preserved;
the runner extracts it locally if necessary. `compile_worker()` compiles a
modified `BoardPosition` ahead of the original jar on the classpath. The only
algorithm adaptation is an unavailable-cell state (9), omitted from unknown
counts, action candidates and clue constraints. Missing cells are not fake
mines and do not contribute to clues. The adapted source retains its original
copyright/license notice; see `third_party/PGMS-CSPStrategy/src/COPYING.text`.

`MaskedWorker.Board` supplies explicit layouts, seeded tie-breaking, clue
counts, marks, automatic expansion and win/loss detection. The solver interacts
through the public `Map` interface and receives no hidden-layout access. The
opening coordinate is passed explicitly. Original CSP guess heuristics and
enumeration logic are retained; this is not a claim of optimal play on masks.

One persistent JVM runs sequential games. A parent-enforced 10-second wall-clock
deadline kills/restarts the worker on timeout. JVM startup is excluded by a
READY handshake; board construction and request overhead are included. Solver
exceptions, invalid actions, worker failures and unfinished returns are errors.
Outcomes are win, mine_loss, timeout and error. No timeout is called an
unsolvable board. Recorded wall times for timeouts are censored observations.

Win rate includes every attempted game in its denominator. Completion rate is
`(wins + mine_losses) / games`. Reports include Wilson intervals and timing
quantiles. Wilson intervals are descriptive game-level intervals: placements
share masks, so these intervals do not measure uncertainty over new geometry
distributions. Report by size, mode, method and their full cross-product.

## Validation

Tests cover density endpoints/integer effects, four-neighbor connectivity,
invalid masks, deterministic generation and placement replay, balanced strata,
manifest corruption, an independent Python reference for Java clues and zero
expansion, explicit adapter errors, timeout detection, and paired rectangular
agreement between original and adapted `BoardPosition` using identical boards,
environment and solver seeds.
