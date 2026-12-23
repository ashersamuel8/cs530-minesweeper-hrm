# Project plan

Status: December 22, 2026. This is the single plan for the project. The "open threads" and "next steps" in older
reports and notes are superseded by it.

**Ground rule:** no classical solver inside any method: no solver-made training labels and no solver/network hybrids.
The CSP solver (Studholme, 2001) is only a yardstick, played on the same boards.

## Research questions

| # | Question |
|---|---|
| Q1 | Does hierarchy help? |
| Q2 | Are recursive models like TRM better (than HRM, and than a network that doesn't recurse)? |
| Q3 | Which approaches and optimizations boost whichever model performs better? |
| Q4 | How well do the models play board shapes, sizes and mine densities they never trained on? |
| Q5 | Does extra training on varied boards improve that? |

## What we already know

Details and sources are in [`3_code_and_results/REPORT.md`](3_code_and_results/REPORT.md).

- **HRM vs TRM, 30 minutes each on a T4 (22.6M vs 21.2M parameters):** HRM was ahead on every board, e.g. 16×16
  59.5% vs 36.8% and expert 4.3% vs 0.5%. Per update they learned at about the same rate, but a TRM update cost
  2.5× more. Thirty minutes is short, so this doesn't settle Q1 or Q2.
- **Best model so far:** HRM medium, 5.7M parameters, 7.3 h of training (the last 2.3 h partly on its own games).
  Win rates 79.9 / 89.9 / 76.8 / 45.1 / 31.5% on 8×8, 9×9, 16×16, 15×13 and expert, against CSP's
  81.2 / 91.5 / 76.3 / 45.1 / 34.4%.
- **More of the same training has stopped helping.** Expert stayed at about 30-32% through another 12 hours.
- **Extra thinking at play time didn't help the existing models**, which weren't trained for it. Strategy 1 targets
  this.
- **CSP on the generalization test set:** 45.8% on the familiar group, falling to 0% when both size and density
  exceed anything in training.

## How every comparison is run

- **Matched budgets:** the same GPU type for the arms of one comparison. Report both optimizer updates and GPU-hours.
- **Same boards:** evaluate every arm on identical boards (`eval --seed`). Use the five standard boards with at least
  2,000 games each (1,500 on expert), with 95% intervals, plus CSP on the same rules.
- **Choose settings before looking at final numbers:** pick checkpoints and settings from training curves or
  validation, not from the final evaluation.
- **Controls for added training:** whenever an arm adds training, the control gets the same number of extra plain
  updates. Otherwise a gain could just be from training longer.
- **Model size:** medium (about 5.7M parameters), since it reached the best results per unit of compute. TRM at that
  size is 384 channels with 2 blocks (about 5.8M).

## Q1: Does hierarchy help?

| Experiment | Arms | Code |
|---|---|---|
| E1a Two-level vs one network | HRM vs TRM at matched size and compute, trained long enough to level off. Add HRM `--full_grad`: it backpropagates through the whole last cycle as TRM does, so HRM vs TRM then differs only in its structure | `--arch hrm` / `--arch trm`, `--full_grad` |
| E1b Hierarchy across space | Multi-scale HRM `--h_scale 2` vs its control `--h_scale 1 --head_reads_l 1`. Multi-scale TRM `--z_scale 2` vs `--z_scale 1 --y_input 1` | strategies 3 and 4 |

Hierarchy helps if HRM beats TRM in E1a (with and without `--full_grad`), or if multi-scale beats its control in
E1b. E1b's larger-board results also feed Q4.

## Q2: Is recursion better?

| Experiment | Arms | Code |
|---|---|---|
| E2a Recursion vs none | The recursive models vs a feed-forward network (no shared weights, no iteration, no memory between moves) at two sizes: 8 blocks (HRM medium's parameters, 1/6 of its compute) and 48 blocks (its depth of computation, about 6× the parameters) | `--arch ff --blocks 8` / `--blocks 48` |
| E2b More thinking at play time | Models trained with deep recursion (`--full_grad --warm_segments K`), then `eval --segments_sweep 1,2,4,8,16`; prop with `eval --iters_sweep 5,10,30,60` | strategies 1 and 5 |
| E2c A third kind of recursion | The propagation network `--arch prop` vs HRM and TRM | strategy 5 |

Recursion helps if the recursive models beat the feed-forward one at matched compute, or if win rates rise as they
get more passes at play time.

## Q3: What boosts the winner?

Call the best architecture from Q1 and Q2 **W**. Each strategy fine-tunes W's checkpoint for the same number of
updates as a control (W plus plain updates). Strategies that help are then combined.

| Strategy | Training | Play time |
|---|---|---|
| 1 Deep recursion | `--full_grad --warm_segments K` (if W doesn't already use it) | more segments |
| 2 Learning from its own mistakes | `--p_agent 0.7 --recover` | |
| 6 Respecting the rules | `--consistency_weight` | `--opt_steps K` (latent optimization) |
| 7 Imagining and searching | `--dream_weight`, `--value` | `--search` on forced guesses |

Report win rates per board and the share of losses that came on forced guesses, which every evaluation now prints.

## Q4 and Q5: Unseen boards

These use the frozen release in [`4_generalization_branch/`](4_generalization_branch/REPORT.md). It has 18 test
groups crossing size, mine density and shape, a validation set, a training sampler that never produces test boards,
and CSP's results on every group.

| Arm | What it is | How |
|---|---|---|
| A | W (with any Q3 gains), trained on rectangles only | `train_masked.py eval` on its checkpoint |
| B | A plus N more updates on rectangles (control) | `minesweeper_rm.py train --init A`, then evaluate |
| C | A plus N more updates on varied boards | `train_masked.py train --init A` |
| D (optional) | W's architecture trained from scratch on varied boards only | `train_masked.py train --arch ...` |

- **Q4** = A on each group, against CSP.
- **Q5** = C minus B on each group.
- Also compare the architectures on larger-than-trained boards: multi-scale models, and prop given more iterations.
  This ties back to Q1 and Q2.
- **Rules from [`PROTOCOL.md`](4_generalization_branch/code/random_boards/PROTOCOL.md):** select on validation only,
  register before the test set, and run the test set once.
- **A, B and C are labelled `protocol_conforming: false`.** The rectangular training boards include the held-out
  ~20.5% density. That doesn't affect Q5, since B and C saw it equally. For Q4, report the in-between-density groups
  as seen. Only D is conforming.

## Status

As of December 22, 2026, 8:10 PM. Every planned run has finished. Who runs what is in
[`TEAM_RUNS.md`](4_generalization_branch/code/slurm/TEAM_RUNS.md).

| Piece | Done | Still open |
|---|---|---|
| Q1, Q2: architectures | all ten designs, 6 hours each; second seed of five. Full-gradient HRM, the TRM control and `prop` win 26-28% of expert games in both runs, HRM and `ff` 18-22%. No evidence that two modules help | second seed of the other five, including `trm` |
| Q2: more thinking at play time (E2b) | 2 and 4 passes on every design: 4 did not help the recursive models overall | `prop` with 5-60 iterations; `deep` with 1 and 8 passes |
| Q3: boosts | `deep`, `recover`, `rules` and `dream` for 30 minutes, then all but `dream` for about 3 hours, against a control: no reliable gain | `dream` dropped |
| Q4: unseen boards | HRM medium on validation and the held-out test: 9.4% against CSP's 22.4% | none |
| Q5: extra training on varied boards | held-out test: C (varied) 17.4%, B (rectangles) 10.8%, C minus B +6.6 (5.7 to 7.6). Han's repeat: +7.0 (6.1 to 7.9) | a run with a different seed |
| Arm D: varied boards from scratch | Han's HRM, 100,000 updates: 28.3% on the development boards against CSP's 38.8% | not run on validation or test |

Work outside the ground rule, reported separately because it uses exact solving or hand-written clue rules: MCTS,
opening provably safe cells first, the value network and the two-click rule. On the held-out test the
value network won 24.1%, the two-click rule 24.5% and the CSP solver 22.4%.

All code is on the `experiments` branch: [`3_code_and_results/code/`](3_code_and_results/code/) for the agent and
[`4_generalization_branch/code/`](4_generalization_branch/code/) for varied boards.

## Order of work

1. **Architecture comparison** (E1a, E1b, E2a-c) on one budget. Pick W.
2. **Boosts** (Q3) on W.
3. **Unseen boards** (Q4, Q5) with the best W.

## Open decisions

- **Decided December 22:** no longer runs of `dream`.
- **Decided December 21:** architecture runs get 6 training hours each on iLab's RTX A4500s; Q3-Q5 start from the
  current best HRM (HRM medium, 7.3 h) instead of waiting for the comparison's winner, to fit the deadline.
- **Branches:** merge `experiments` into `main` and delete the merged strategy branches.
