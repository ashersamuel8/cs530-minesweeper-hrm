# HRM + MCTS development pilot

Slurm job 2071317 evaluated the 100,000-update masked HRM checkpoint
on 96 deterministically selected development boards. The same checkpoint,
board order, batch size, and CUDA device were used for budgets 0, 12, and
40. Budget 0 is a fresh standalone HRM run for timing and paired outcomes.
The comparison also joins the saved full HRM and CSP runs by board ID.

Search runs only when HRM has no cell below its usual click threshold.
The root considers the existing HRM choice and up to three alternatives.
Each simulation samples one layout that satisfies the visible clues and
total mine count, then follows at most four clicks. The tree branches on
revealed observations. It scores wins first, then survival and board
progress. The model supplies probabilities once at the root. Simulated
moves use visible clues and reuse those root probabilities for ordering.
The sampler uses bounded, randomized backtracking, so its layout draws
approximate the posterior. If the search cannot visit every candidate
twice, it keeps the original click.

Runtime is the evaluator's batched wall time. Search seconds measure
the local search calls and exclude the initial HRM inference. The frozen
test set was not used.

Run each budget with the same original development manifest and release.

```sh
python train_masked.py eval --release ../results/08_generalization_v1 \
  --ckpt /path/to/hrm-100k-seed0/best.pt --split development \
  --development-manifest ../results/07_random_boards/development_v1 \
  --games 96 --search-simulations 12 --device cuda --batch-size 8 \
  --threads 4 --out /path/to/pilot/budget-12
```

## Results

| Policy | Wins out of 96 | Seconds per game | Paired gains | Paired losses |
|---|---:|---:|---:|---:|
| HRM | 26 | 0.119 | | |
| HRM + MCTS, 12 simulations | 28 | 0.169 | 3 | 1 |
| HRM + MCTS, 40 simulations | 27 | 0.247 | 4 | 3 |
| Archived CSP | 34 | | | |

All standalone HRM outcomes matched the archived run on the same board IDs.
The 12-simulation policy changed 320 of 529 guess decisions and averaged
10.7 ms of search per guess. The 40-simulation policy changed 299 of 469
guess decisions and averaged 30.6 ms of search per guess. Neither budget
showed a clear gain on this sample. The paired outcomes are in
[comparison.json](comparison.json).

## Deduction-only comparison

Slurm job 2071323 ran the same 96 boards and checkpoint with
`--deduction-only`. When HRM was about to guess, the policy applied
mine-count propagation and subset differences between visible clues and
the global mine count. It kept the HRM click if it could prove that click
safe or could not prove any other cell safe. Otherwise it clicked the
first proven-safe cell in board order. The existing MCTS budgets used
their original policy.

Deduction won 29 games, compared with 26 for HRM alone, 28 for
12-simulation MCTS, and 27 for 40-simulation MCTS. Against standalone HRM,
four losses became wins and one win became a loss. Deduction changed 121
of 618 guesses and spent 2.2 ms per guess in its decision code. The
12-simulation MCTS run spent 10.7 ms per guess in search. Whole-game times
came from separate Slurm jobs.

See [the paired deduction results](deduction/comparison.json). The small
sample does not establish a win-rate difference between the policies.

## Terminal-click audit

Slurm job 2071325 replayed standalone HRM with `--audit-clicks` on the
same 96 boards. A confident decision reveals cells below the existing
0.002 mine-probability threshold. A batch is a single decision that
reveals multiple cells.

| Decision | Total | Ended in mine loss |
|---|---:|---:|
| Guess | 557 | 56 |
| Confident single click | 145 | 0 |
| Confident batch | 493 | 14 |

All 96 win/loss outcomes matched the earlier run. Two replays differed
in probe count or remaining safe cells, so the recovery analysis used
the 94 games that matched on all recorded outcome fields. Of the three
losses the 12-simulation policy turned into wins, two ended on a baseline
guess and one on a confident batch. Earlier changed moves can alter the
whole trajectory, so this classification cannot identify the move
responsible for a recovery.

See [the decision audit](audit/comparison.json).

## One-click HRM comparison

Slurm job 2071346 replayed the audited 96 boards with `--single-click
--audit-clicks`. It revealed exactly one lowest-risk cell, then reran
HRM on the updated board. The checkpoint, refinement count, threshold
used to classify confidence, and development board IDs were held fixed.

| Policy | Wins | Guess losses | Confident losses | Decisions | Mean seconds per game |
|---|---:|---:|---:|---:|---:|
| Baseline HRM | 26 | 56 | 14 | 1,195 | 0.188 |
| One-click HRM | 26 | 57 | 13 | 5,499 | 0.549 |

One baseline batch loss became a win and one baseline win became a guess
loss. Confident mine hits remained possible when clicks were made one at
a time. This intervention changes both the observations and the number
of recurrent updates, so the experiment compares two policies and
cannot isolate calibration. Timing came from separate Slurm jobs.
See [the paired one-click comparison](single/comparison.json).

## Were the high-confidence mine clicks provable?

Slurm job 2071391 replayed both HRM policies and recorded visible clues
immediately before each fatal confident move. The replay matched all
prior win/loss outcomes. The analysis fixed each clicked mine to safe and
checked whether any layout with the correct total mine count could satisfy
every revealed clue. It used the actual layout only to identify the clicked
mines that needed checking.

| Policy | Confident losses | Losses with every clicked mine provable | Mine clicks that could be safe in a compatible layout |
|---|---:|---:|---:|
| Batched HRM | 14 | 1 | 16 of 17 |
| One-click HRM | 13 | 1 | 12 of 13 |

Every query resolved within the search bound. A consistency filter could
have rejected all fatal mine clicks in one confident loss per policy at the
recorded decision. This does not establish that filtering would win the
game. The audit samples fatal moves, so it cannot estimate reliability
across all predictions made below the confidence threshold.

From `4_generalization_branch/code`, reproduce the constraint check with:

```sh
python -m random_boards.audit_hrm_confidence \
  ../results/13_hrm_mcts_pilot/confidence ../results/13_hrm_mcts_pilot \
  ../results/07_random_boards/development_v1
```

## Calibration of selected HRM clicks

Slurm job 2071393 replayed standalone HRM on 480 balanced development
games across 392 masks with `--audit-calibration`. All game outcomes
matched the archived 24,000-game development replay. Each selected cell
was counted once with the probability scored before the reveal, including
each selected cell in a simultaneous batch. The analysis covers cells
the policy actually clicked.

Below the 0.2% confidence threshold, 85 of 26,187 selected cells
contained mines. The mean predicted risk was 0.0488% and the observed
risk was 0.3246%, about 6.7 times the prediction. A bootstrap that
resampled board masks gave a 95% interval of 0.253% to 0.404% for the
observed rate. The largest share of below-threshold mine hits came from
the 0.1% to 0.2% prediction band, with 43 hits in 4,592 clicks.

The frozen test set was held out. See
[calibration by probability band](calibration/comparison.json).

## Confidence threshold comparison

Slurm job 2071410 replayed three thresholds on the same 480 development
games using one GPU. The board IDs were disjoint from the calibration
sample and all earlier 96-board trials. The new and calibration samples
shared 153 configurations with different mine placements. Search and
deduction were disabled.

| Threshold | Wins | Guess losses | Confident single losses | Confident batch losses | Mean seconds per game |
|---|---:|---:|---:|---:|---:|
| 0.2% | 149 | 251 | 4 | 76 | 0.167 |
| 0.1% | 148 | 269 | 6 | 57 | 0.205 |
| 0.05% | 151 | 277 | 4 | 48 | 0.286 |

Against 0.2%, the 0.05% policy turned nine losses into wins and seven
wins into losses. The paired difference was +0.42 percentage points,
with a mask-bootstrap 95% interval of -1.21 to +2.07 percentage points.
The default remains 0.2%. See [the paired comparison](thresholds/comparison.json).

## Incremental value of MCTS after clue deduction

Slurm job 2071414 compared the same 240 development games at offset
960 with a fixed 0.2% confidence threshold and the 100,000-update HRM
checkpoint. The comparison used two policies on the same GPU. Both
take a proven-safe click when possible. Only the combined policy runs
12 simulations if the clues cannot prove a safe cell.

| Policy | Wins out of 240 | Mean seconds per game |
|---|---:|---:|
| HRM + clue deduction | 72 | 0.216 |
| HRM + clue deduction, then MCTS | 70 | 0.239 |
| Archived standalone HRM | 70 | |
| Archived CSP | 97 | |

Search ran on 618 of the combined policy's 1,704 guess decisions and
overrode HRM's choice 462 times. It turned two deduction-policy losses
into wins and four wins into losses. The paired win-rate difference
was -0.83 percentage points, with a mask-bootstrap 95% interval from
-2.94 to +1.23 percentage points. The frozen test set was held out.
See [the paired comparison](deduction_then_mcts/comparison.json).

## First MCTS override trace

Slurm job 2071416 replayed the combined policy on the same 240 boards.
For each board where search changed a click, it recorded the first such
state, HRM scores, posterior layout draws, root visits and rollout
scores. The six games whose outcomes changed and 12 seeded unchanged
controls were checked using exact mine probabilities under uniform
compatible layouts. The exact count weights frontier assignments by
their possible mine placements outside the frontier.

All six flipped games had equal exact risk for the two moves at the
first override, and the chosen move in each received only three or
four root visits. One of the four lost games hit a mine immediately
after switching between two 50% choices. In that case the new move
was a mine in seven of the 12 simulated layouts versus five for the
old move, yet its adaptively sampled rollout score was higher.
In the other three losses, both first-override choices were safe on
the actual board. The trace does not resolve their later decisions.
One unchanged control replaced an exactly safe cell with a 16.8%-risk
alternative that happened to be safe on that board.

See [the first-override trace](deduction_then_mcts/trace/comparison.json).

## Paired full-game rollouts from the first override

The original 12 draws gave a mean absolute mine-frequency error of
10.7 percentage points across the 36 original and replacement candidates.
Eight candidates with positive exact mine risk drew zero mines. Independent
uniform draws at the same budgets would average 8.7 points of absolute
error and 3.8 zero-mine candidates at these observed risks. This comparison
uses selected override states and correlated candidates, so it does not
separate sampler bias from finite-sample variation.

The follow-up used the first-override states already recorded in the trace.
It counted constrained assignments and weighted each by its number of
unconstrained completions. It enumerated every layout in the states with
two and seven compatible layouts, and used 128 identical layout draws
for both clicks in each other state. After the first click, both sides used
the same deterministic visible-clue solver until the game ended.

| States | Original click had more wins | MCTS click had more wins | Tie |
|---|---:|---:|---:|
| Six outcome flips | 4 | 1 | 1 |
| Twelve unchanged controls | 0 | 3 | 9 |
| All 18 | 4 | 4 | 10 |

In the two-layout case, each click won one layout. More samples could
resolve the estimated difference between the clicks toward zero, while
the actual click still has 50% mine risk. The full-game rollouts assess
the chosen first click under the shared heuristic continuation. They do
not measure what an HRM continuation or optimal play would achieve.

See [paired rollout results](deduction_then_mcts/paired_rollouts/comparison.json).

## Paired rollouts with HRM continuation

The follow-up forces one candidate click on each compatible layout,
then uses the 100,000-update HRM checkpoint with clue deduction for both
continuations. Both candidates process the same saved root observation
from a reset recurrent state before the forced click. The original
game's recurrent state is unavailable in the trace.

The two states that fit exhaustive local CPU checks had two and seven
compatible layouts. In the first, both clicks won one layout. In the
second, the original click won four layouts and the MCTS choice won
three. See [the exhaustive CPU results](deduction_then_mcts/paired_rollouts/hrm_cpu_exact_cases.json).
Slurm job 2071428 covers all 18 states, drawing 32 shared layouts for
states that exceed that count.

The full HRM continuation job completed all 18 states and evaluated
521 paired layouts. The original click had more wins in four states,
the MCTS choice in three, and eleven were tied. Under equal weighting
of the states, estimated win rates were 22.10% for the original click
and 21.65% for the MCTS choice. See
[the full continuation results](deduction_then_mcts/paired_rollouts/hrm_continuation.json).

## One-click information value at identical mine risk

Slurm job 2071438 compared HRM plus clue deduction against the same
policy with one-click lookahead, over 240 paired development games at
offset 1200. Both used the same checkpoint, 0.2% confidence threshold
and GPU. After deduction fails, the new policy keeps the HRM shortlist,
enumerates compatible frontier assignments with a bounded budget and
only compares alternatives with the same exact mine probability as
the original click. It draws 12 shared uniform compatible layouts,
or evaluates all layouts when there are 12 or fewer. Each click earns
one point per other cell revealed by the flood or proved safe by a
new clue or a direct clue-subset difference. A mine earns zero. The
policy keeps the original move if enumeration exceeds the bound or
the estimated gain is too small. For sampled layouts, the gain must
exceed two estimated paired standard errors. The policy does not run
rollouts after the hypothetical reveal.

| Policy | Wins out of 240 | Guess decisions | Guess losses | Mean ms/game |
|---|---:|---:|---:|---:|
| HRM + clue deduction | 69 | 1,808 | 120 | 212 |
| HRM + clue deduction + one-step lookahead | 72 | 1,822 | 117 | 235 |

Lookahead was called 676 times, evaluated at least one equal-risk
alternative 397 times, and changed 67 clicks. It turned four losses into
wins and one win into a loss. The paired win-rate difference was
+1.25 percentage points, with a mask-bootstrap 95% interval of
-0.42 to +3.24 points. The frozen test set was held out.
See [the paired comparison](one_step/comparison.json).

## One-click confirmation on 2,400 development games

Slurm job 2075194 replayed both policies on the same 2,400 games at
development offset 1440. The games span 48 strata, with 50 per stratum,
and have no game IDs in common with the earlier pilot samples. Both
policies retained the 0.2% confidence threshold.

| Policy | Wins | Win rate | Guess decisions | Mean ms/game |
|---|---:|---:|---:|---:|
| HRM + clue deduction | 695 | 28.96% | 16,720 | 169 |
| HRM + clue deduction + one-step lookahead | 702 | 29.25% | 16,607 | 190 |

Lookahead changed 704 clicks, turned 24 losses into wins, and turned 17
wins into losses. The paired gain was +0.29 percentage points with a
mask-bootstrap 95% interval of -0.20 to +0.78 points. Mean time per game
rose by 12.5%. See [the confirmation results](one_step_confirm/comparison.json).
