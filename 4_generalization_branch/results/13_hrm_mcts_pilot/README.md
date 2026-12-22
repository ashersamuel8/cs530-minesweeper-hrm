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

## Exact mine probability for unresolved guesses

Slurm job 2075222 evaluated both policies on 480 paired development
games at offset 3840, with ten games in each of 48 strata. Both used
the same 100,000-update HRM checkpoint, 0.2% confidence threshold, and
clue deduction. On unresolved guesses the experimental policy enumerated
compatible frontier assignments with a 2,048-node cap, weighted each
assignment by its off-frontier completions, and chose the covered cell
with the lowest mine probability. It retained the original HRM choice
on a tie or if enumeration hit the cap.

| Policy | Wins | Guess losses | Confident batch losses | Mean ms/game |
|---|---:|---:|---:|---:|
| HRM + clue deduction | 143 | 226 | 91 | 171 |
| HRM + clue deduction + exact guess risk | 143 | 223 | 94 | 207 |

Exact enumeration completed 1,205 of 1,400 attempts and changed the
choice 362 times. Five losses became wins, and five wins became losses.
The mask-bootstrap 95% interval for the paired gain was -1.28 to +1.27
percentage points. Both policies had 20 confident single losses.
See [the paired comparison](exact_risk/comparison.json).

## Same-state HRM versus exact constraints

Slurm job 2075227 replayed standalone HRM on 144 fresh development
games at offset 4320. For each game a seeded reservoir sampled at most
one guess and one confident decision, uniformly within that decision
type. The audit then used only the displayed clues and total mine count
to enumerate compatible layouts, with an 8,192-node cap.

Of 121 sampled guesses, 118 were solved exactly. In 57 of those states
a safe click was provable. HRM selected a proven-safe cell in 46 and
passed it over for a risky cell in 11. In the other 61 solved guess states,
HRM chose a minimum-risk cell 48 times. Thirteen choices carried extra
risk, including six over five percentage points above the minimum.
The mean excess risk across all 61 states was 3.05 percentage points,
with a median of zero.

Of 99 sampled confident states, 90 were solved exactly. None of the
657 selected cells in those states was a provable mine. A further
12 sampled states across both types exceeded the enumeration cap. The
samples characterize typical decisions within games, rather than all
decisions or specifically the moves that ended games.
See [the exact constraint audit](constraint_audit/comparison.json).

## Auxiliary supervision for proven-safe cells

Slurm job 2075228 warm-started both arms from the same masked HRM
100,000-update checkpoint. Both used 400 updates, a 1e-5 learning rate,
seed 0, batch size 8, and the existing training sampler and mine
prediction objective. The auxiliary arm additionally minimized a
zero-mine BCE target on unrevealed cells proved safe by visible
clues and the global mine count, normalized by the number of labels
and weighted by 0.15. The control used the existing loss only. Because
the training action mix is oracle-only in both arms, model predictions
do not change the training trajectories.

The pilot uses a 144-game validation sample and evaluates the original
checkpoint and both 400-update checkpoints on the same 240 development
game IDs at offset 4464. All use standalone HRM and the 0.2% click
threshold. The frozen test set is held out.

| Checkpoint | Wins on 240 development games | Missed proven-safe clicks in audited guesses |
|---|---:|---:|
| Original HRM | 61 | 17 / 111 |
| Continued training, standard loss | 70 | 14 / 124 |
| Continued training, auxiliary safe labels | 68 | 14 / 118 |

The auxiliary arm used 35,748 safe labels, counting appearances across
training batches. Compared with continued training alone, it gained four
games and lost six, for -0.83 percentage points with a mask-bootstrap
95% interval from -3.69 to +1.69 points. Validation favored the auxiliary
arm (36.81% versus 34.03%), while development wins did not. The click
audit samples each model's own trajectory, so its denominators represent
different decision states. See [the fine-tuning comparison](safe_label_training/comparison.json).

## Exhausting proven-safe clicks before HRM

Slurm job 2086187 evaluated 480 paired development games at offset
4704. Both policies used the same HRM checkpoint and 0.2% threshold.
The control consulted clue deduction when HRM would guess and
selected one proven-safe cell. The experimental policy exhausted
all batches of cells proved safe by the same deduction rules before
each HRM decision. The recurrent state was carried between HRM
decisions and was not advanced during the deterministic phase.

| Policy | Wins | Win rate | HRM decisions | Mean ms/game |
|---|---:|---:|---:|---:|
| HRM + clue deduction | 144 | 30.00% | 7,595 | 170 |
| Exhaust proven-safe cells, then HRM | 172 | 35.83% | 1,484 | 85 |

The experimental policy gained 35 wins and lost seven, a paired
difference of +5.83 percentage points (mask-bootstrap 95% interval
+3.09 to +8.61). It completed 6,362 proof passes that explicitly
clicked 44,581 safe cells. The archived CSP won 174 of these same
games. These results apply to the development sample. See
[the paired comparison](proof_closure/comparison.json).

### Confirmation on 2,400 fresh games

Slurm job 2086193 repeated the comparison at development offset 5184.
The 2,400 game IDs were disjoint from all prior pilot replays, with
50 per stratum. Both arms used the same checkpoint, 0.2% threshold,
batch size, and GPU. The archived CSP outcomes were joined by game ID.

| Policy | Wins | Win rate | HRM decisions | Mean ms/game |
|---|---:|---:|---:|---:|
| HRM + clue deduction | 737 | 30.71% | 35,400 | 153 |
| Exhaust proven-safe cells, then HRM | 881 | 36.71% | 7,506 | 89 |
| Archived CSP | 936 | 39.00% | | |

The proof-first policy gained 163 games and lost 19, for a paired win-rate
increase of 6.00 percentage points (mask-bootstrap 95% interval
4.93 to 7.20). Mean runtime decreased by 41.8%. It won 133 games that
archived CSP lost, while CSP won 188 that it lost. The frozen test set
was not used. See [the confirmation results](proof_closure_confirm/comparison.json).

### Baseline for subsequent HRM policy experiments

Use proof-first HRM with `--batch-proven-safe` as the paired control
for subsequent development-set policy experiments. It exhausts the
current visible-clue deduction rules before each HRM decision. Match
the checkpoint, confidence threshold, board IDs, batch size, and device
between variants. The reference checkpoint is the 100,000-update
masked HRM checkpoint with SHA-256
`fdf1042fbf146240c30a0617e1d64759224516a9808fe74b794d2b689a7db3d9`.
Keep archived standalone HRM and CSP outcomes for historical comparisons.

From `4_generalization_branch/code`, reproduce the 2,400-board control run
with the original development manifest and the frozen release:

```sh
python train_masked.py eval --release ../results/08_generalization_v1 \
  --ckpt /path/to/hrm-100k-seed0/best.pt --split development \
  --development-manifest ../results/07_random_boards/development_v1 \
  --games 2400 --development-offset 5184 --threshold 0.002 \
  --batch-proven-safe --audit-clicks --batch-size 8 --device cuda \
  --out /path/to/proof-first-baseline
```

## Fatal-guess audit of the proof-first baseline

Slurm job 2086201 replayed proof-first HRM on 480 fresh development
games at offset 7584, ten per stratum. The policy won 174 games and
lost 306. For the 268 losses in the guess branch, the audit used only
the pre-click visible clues and total mine count. It computed exact
per-cell mine probabilities with a 100,000-node enumeration cap.

| Fatal guess classification | States |
|---|---:|
| Chosen cell tied for minimum exact mine risk | 139 |
| Strictly lower-risk click available, with no provably safe cell | 106 |
| Provably safe cell available | 13 |
| Enumeration cap reached | 10 |

Within the 106 ranked misses, the selected mine probability exceeded
the minimum by 13.03 percentage points on average and 9.08 at the median.
In 77 cases the excess exceeded five percentage points. The categories
describe fatal guesses only and do not estimate an error rate across
all guesses or the win-rate gain from replacing those clicks. See
[the audit results](fatal_guess_audit/comparison.json).

## Conditional mine-probability labels

Slurm job 2086207 compared two 400-update continuations from the same
100,000-update HRM checkpoint. Both used the same oracle-only training
trajectories, seed, learning rate, batch size, and 240 development games
at offset 8064. The control used the existing hard action labels. The
posterior arm added a weight-0.5 binary cross-entropy loss against exact
conditional mine probabilities for ambiguous cells in states where exact
deduction found no safe click. Labels were computed from visible clues
and the global mine count, without using the hidden layout.

| Arm | Wins / 240 | Paired gains | Paired losses | Mean excess mine risk on fixed states | Ambiguous-cell Brier score |
|---|---:|---:|---:|---:|---:|
| Continued training, standard loss | 98 | | | 4.72 pp | 0.001527 |
| Continued training + posterior labels | 100 | 2 | 0 | 4.78 pp | 0.001514 |

The paired win-rate gain was 0.83 percentage points, with a mask-bootstrap
95% interval from 0.00 to 2.12 points. The fixed-state readout used the
same 245 fatal-guess states for all checkpoints and reset recurrent state
for each snapshot. Standard fine-tuning chose a minimum-risk cell in 152
states; posterior fine-tuning did so in 151. Their mean excess risks were
4.72 and 4.78 percentage points, respectively. Posterior fine-tuning's
Brier score was slightly lower, 0.001514 versus 0.001527. The original
checkpoint scored 141 minimum-risk choices, 5.52 points mean excess risk,
and 0.001899 Brier score.

The posterior arm encountered 31 eligible state appearances during the
400 updates, contributing 11,868 cell labels. The whole-game result is a
small development-set pilot and does not establish a win-rate improvement.
The fixed-state audit is conditioned on fatal guesses from a separate
480-game replay, so it is diagnostic rather than a representative sample
of all decisions. The frozen test set was not used. See
[the paired training and evaluation results](posterior_label_training/comparison.json)
and [fixed-state readout](posterior_label_training/fixed_states.json).
