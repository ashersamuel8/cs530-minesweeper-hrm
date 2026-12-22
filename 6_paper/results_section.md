# Results

## Setup of the architecture comparison

We trained every architecture from scratch for six hours on one NVIDIA RTX A4500, with the same data generator, optimizer and random seed. All models have 5.6–5.8M parameters except the 48-block feed-forward network, which matches HRM's depth of computation and therefore has 33.7M. Because the budget is time, architectures with cheaper updates received more of them (Table 1).

The propagation network is the one exception to the shared learning rate. Its first run, at 6e-4, diverged, so we retrained it from scratch at 2e-4.

**Table 1.** Models and training budget.

| Model | Parameters | Updates in 6 h | Learning rate |
| --- | --- | --- | --- |
| HRM | 5.7M | 491k | 6e-4 |
| HRM, full gradient | 5.7M | 418k | 6e-4 |
| HRM, multi-scale | 5.7M | 632k | 6e-4 |
| HRM, multi-scale control | 5.7M | 487k | 6e-4 |
| TRM | 5.8M | pending | pending |
| TRM, multi-scale | 5.8M | 516k | 6e-4 |
| TRM, multi-scale control | 5.8M | 271k | 6e-4 |
| Propagation network | 5.6M | 83k | 2e-4 |
| Feed-forward, 8 blocks | 5.7M | 797k | 6e-4 |
| Feed-forward, 48 blocks | 33.7M | 147k | 6e-4 |

Each trained model then played 3,000 games on each beginner board, 2,000 on each intermediate board and 1,500 on expert. Brackets show 95% Wilson intervals. Each model played its own random boards, so we compare models with two-proportion z-tests, treating the games as independent. We tested 12 pairs of models on the five standard boards. A difference is called significant only if it survives Holm's correction for those 60 tests (p < 0.05). These tests cover evaluation noise only, not the variation between training runs.

The CSP solver of Studholme (2001) is a yardstick. No model uses it in training or play.

**Table 2.** Win rate (%) on the five standard boards after six hours of training.

| Model | 8×8, 10 mines | 9×9, 10 | 16×16, 40 | 15×13, 40 | 30×16, 99 (expert) |
| --- | --- | --- | --- | --- | --- |
| HRM | 76.9 (75.3–78.3) | 90.4 (89.3–91.4) | 71.1 (69.1–73.0) | 40.9 (38.8–43.1) | 22.2 (20.2–24.4) |
| HRM, full gradient | 75.0 (73.5–76.5) | 87.2 (85.9–88.3) | 70.2 (68.2–72.2) | 40.5 (38.4–42.7) | 27.1 (24.9–29.4) |
| HRM, multi-scale | 79.8 (78.4–81.2) | 91.4 (90.3–92.3) | 72.9 (70.9–74.8) | 42.6 (40.4–44.8) | 21.9 (19.9–24.1) |
| HRM, multi-scale control | 76.1 (74.5–77.6) | 88.6 (87.4–89.7) | 68.0 (65.9–70.0) | 42.0 (39.9–44.2) | 21.7 (19.7–23.9) |
| TRM | pending | pending | pending | pending | pending |
| TRM, multi-scale | 79.6 (78.2–81.0) | 90.8 (89.7–91.8) | 72.4 (70.4–74.3) | 39.0 (36.8–41.1) | 20.8 (18.8–22.9) |
| TRM, multi-scale control | 80.4 (78.9–81.8) | 90.1 (89.0–91.1) | 72.8 (70.9–74.8) | 40.9 (38.7–43.0) | 26.7 (24.6–29.0) |
| Propagation network | 77.4 (75.8–78.8) | 89.7 (88.5–90.7) | 70.7 (68.7–72.7) | 42.9 (40.7–45.0) | 27.4 (25.2–29.7) |
| Feed-forward, 8 blocks | 78.5 (77.0–79.9) | 89.5 (88.4–90.5) | 71.5 (69.5–73.5) | 40.6 (38.5–42.8) | 21.2 (19.2–23.3) |
| Feed-forward, 48 blocks | 77.0 (75.4–78.4) | 89.0 (87.8–90.0) | 65.7 (63.5–67.7) | 38.3 (36.2–40.5) | 13.2 (11.6–15.0) |
| *CSP solver (reference)* | 81.2 (79.5–82.9) | 91.5 (90.2–92.6) | 76.3 (74.4–78.2) | 45.1 (43.0–47.3) | 34.4 (32.3–36.5) |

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

| Model | Won | Lost on a forced guess | Lost on a move judged safe |
| --- | --- | --- | --- |
| HRM | 22.2 | 56.4 | 21.4 |
| HRM, full gradient | 27.1 | 58.5 | 14.4 |
| HRM, multi-scale | 21.9 | 52.5 | 25.5 |
| HRM, multi-scale control | 21.7 | 49.3 | 28.9 |
| TRM | pending | pending | pending |
| TRM, multi-scale | 20.8 | 54.1 | 25.1 |
| TRM, multi-scale control | 26.7 | 55.1 | 18.1 |
| Propagation network | 27.4 | 68.5 | 4.1 |
| Feed-forward, 8 blocks | 21.2 | 55.9 | 22.9 |
| Feed-forward, 48 blocks | 13.2 | 55.5 | 31.3 |

**The propagation network almost never lost on a move it judged safe:** 4.1% of games, against 22.9% for the 8-block feed-forward network. Nearly all of its losses were forced guesses. Guesses are defined by each model's own confidence, so a more cautious model will record more of them, and some may have been avoidable.

### More thinking at play time

We doubled the recurrent passes per move from two to four without retraining.

**Table 4.** Win rate (%) pooled over the seven completed recursive models.

| Safety threshold | Passes per move | 16×16, 40 | 15×13, 40 | 30×16, 99 (expert) |
| --- | --- | --- | --- | --- |
| 0.2% | 2 | 71.2 | 41.2 | 24.0 |
| 0.2% | 4 | 69.9 | 39.9 | 22.2 |
| 0.05% | 2 | 72.2 | 42.1 | 26.0 |
| 0.05% | 4 | 71.6 | 40.3 | 23.7 |

**Extra passes did not help.** Win rates were slightly lower with four passes on all three boards, at both safety thresholds. These models were trained with two passes, so this does not rule out gains for models trained to use more.

## Board settings not seen in training

Three rectangular boards used size and mine-count combinations that never appeared in training.

**Table 5.** Win rate (%) on board settings not used in training.

| Model | 16×16, 50 mines | 30×16, 80 | 24×24, 90 |
| --- | --- | --- | --- |
| HRM | 43.6 (40.6–46.7) | 54.9 (51.8–58.0) | 63.5 (60.5–66.4) |
| HRM, full gradient | 46.3 (43.2–49.4) | 59.0 (55.9–62.0) | 62.9 (59.9–65.8) |
| HRM, multi-scale | 44.8 (41.7–47.9) | 51.7 (48.6–54.8) | 63.6 (60.6–66.5) |
| HRM, multi-scale control | 45.7 (42.6–48.8) | 50.8 (47.7–53.9) | 59.0 (55.9–62.0) |
| TRM | pending | pending | pending |
| TRM, multi-scale | 45.7 (42.6–48.8) | 54.6 (51.5–57.7) | 64.3 (61.3–67.2) |
| TRM, multi-scale control | 44.6 (41.5–47.7) | 58.2 (55.1–61.2) | 65.5 (62.5–68.4) |
| Propagation network | 45.5 (42.4–48.6) | 60.0 (56.6–63.3) | 64.0 (61.0–66.9) |
| Feed-forward, 8 blocks | 45.9 (42.8–49.0) | 54.2 (51.1–57.3) | 62.4 (59.4–65.3) |
| Feed-forward, 48 blocks | 37.2 (34.3–40.2) | 45.9 (42.8–49.0) | 51.5 (48.4–54.6) |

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
