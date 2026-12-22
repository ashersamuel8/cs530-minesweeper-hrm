# Results

## Setup of the architecture comparison

We trained every architecture from scratch for six hours on one NVIDIA RTX A4500, with the same data generator, optimizer and random seed. All models have 5.6–5.8M parameters except the 48-block feed-forward network, which matches HRM's depth of computation and therefore has 33.7M. Because the budget is time, architectures with cheaper updates received more of them (Table 1).

The propagation network is the one exception to the shared learning rate. Its first run, at 6e-4, diverged, so we retrained it from scratch at 2e-4.

**Table 1.** Models and training budget.

{{SETUP}}

Each trained model then played 3,000 games on each beginner board, 2,000 on each intermediate board and 1,500 on expert. Brackets show 95% Wilson intervals. Each model played its own random boards, so we compare models with two-proportion z-tests, treating the games as independent. We tested 12 pairs of models on the five standard boards. A difference is called significant only if it survives Holm's correction for those 60 tests (p < 0.05). These tests cover evaluation noise only, not the variation between training runs.

The CSP solver of Studholme (2001) is a yardstick. No model uses it in training or play.

**Table 2.** Win rate (%) on the five standard boards after six hours of training.

{{MAIN}}

## Does hierarchy help?

**We found no consistent benefit from hierarchy.** We tested it in two ways.

*Two networks or one.* HRM uses two networks that update at different rates; TRM uses a single network. [PENDING: HRM vs TRM result.] The closest completed model to TRM is its multi-scale control, a single-scale TRM that also sees the board when it updates its answer. It won 26.7% of expert games against 22.2% for HRM, but this difference does not survive the correction; its lead on 8×8 (80.4% against 76.9%) does. Training HRM with gradients through its whole last cycle, as TRM does, gave an expert win rate of 27.1%, level with the TRM control; its gain over the standard HRM does not survive the correction either. The full-gradient HRM was, however, significantly weaker than that control on both beginner boards.

*Hierarchy across space.* The multi-scale models run part of their computation on a coarser grid. In HRM this gave significant gains over the matching control on 8×8 (+3.8 points), 9×9 (+2.8) and 16×16 (+4.9), with no measurable change on 15×13 or expert. In TRM it gave no significant gain on any board and lowered the expert win rate by 5.9 points, a significant loss. The multi-scale models also completed more updates in the same time (Table 1), so the HRM gain may partly reflect more training.

## Does recursion help?

**Recursion helped on expert boards, but only in some designs, and we measured no gain on the intermediate boards.** The 8-block feed-forward network has the same number of parameters as HRM but reuses no weights and carries no memory between moves. It won 71.5% of 16×16 games and 40.6% of 15×13 games, and no recursive model we compared with it differed significantly on either board.

On expert, three recursive models beat its 21.2% by a significant margin: the propagation network (27.4%), the full-gradient HRM (27.1%) and the TRM control (26.7%). The standard HRM (22.2%) did not. The propagation network reached the highest expert win rate with only 83,000 updates, about a tenth of the feed-forward network's 797,000.

Depth without weight sharing was not a substitute. The 48-block network was significantly worse than the 8-block one on 16×16 and expert (13.2%). It completed only 147,000 updates in six hours, so it may be undertrained, and this result does not show that deeper feed-forward networks are worse in general.

### How the models lose

A move is a *forced guess* when the model rates no hidden cell below a 0.2% chance of being a mine. Table 3 splits expert games by how they ended.

**Table 3.** Outcomes of expert games (% of all games).

{{LOSS}}

**The propagation network almost never lost on a move it judged safe:** 4.1% of games, against 22.9% for the 8-block feed-forward network. Nearly all of its losses were forced guesses. Guesses are defined by each model's own confidence, so a more cautious model will record more of them, and some may have been avoidable.

### More thinking at play time

We doubled the recurrent passes per move from two to four without retraining.

**Table 4.** Win rate (%) pooled over the seven completed recursive models.

{{THINK}}

**Extra passes did not help.** Win rates were slightly lower with four passes on all three boards, at both safety thresholds. These models were trained with two passes, so this does not rule out gains for models trained to use more.

## Board settings not seen in training

Three rectangular boards used size and mine-count combinations that never appeared in training.

**Table 5.** Win rate (%) on board settings not used in training.

{{NEW}}

On these boards, the eight completed models other than the 48-block network were within about three points of each other on 16×16 with 50 mines. The spread was wider on 30×16 with 80 mines (50.8–60.0%) and 24×24 (59.0–65.5%). The 48-block network was the weakest on all three.

## Comparison with the classical solver

**No model matched the CSP solver on expert after six hours.** The best reached 27.4%, against 34.4% for CSP. Our strongest agent is an earlier 5.7M-parameter HRM trained for 7.3 hours: five on a Kaggle T4 and 2.3 on an RTX 4090, the latter with 30% of its training games played by the agent itself. Its training differs in hardware, length and data, so it is not part of the comparison above.

**Table 6.** Win rate (%) of our strongest agent and the CSP solver.

| | 8×8, 10 mines | 9×9, 10 | 16×16, 40 | 15×13, 40 | 30×16, 99 (expert) |
|---|---|---|---|---|---|
| Strongest HRM | 79.9 | 89.9 | 76.8 | 45.1 | 31.5 |
| CSP solver | 81.2 | 91.5 | 76.3 | 45.1 | 34.4 |

The agent is level with CSP on both intermediate boards and one to three points behind on the beginner and expert boards.

## Limitations

- **One training run per architecture.** Win rates measured every 30 minutes during training often moved by ten points or more between checks, so differences of a few points in the final results could change with another seed.
- **Equal time is not equal updates.** Update counts ranged from 83,000 to 797,000.
- **Training stability differed.** The propagation network needed a lower learning rate. The standard TRM broke down in all three attempts at 6e-4: twice from scratch and once when resumed from its 2-hour checkpoint. [PENDING: how the reported TRM run was trained.]
