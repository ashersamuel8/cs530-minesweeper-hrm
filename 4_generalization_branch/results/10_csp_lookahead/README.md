# CSP lookahead on development boards

This experiment compares the existing masked CSP with a policy that reranks
unconstrained guesses. It uses identical openings, mine placements, and solver
seeds for each pair. The experimental sampler has its own random stream.

When the CSP chooses an unconstrained guess, the sampler considers that cell
and up to seven other covered cells that are unflagged and touch no visible
clue. These candidates have equal mine risk under the uniform layout prior
conditioned on the visible clues and flags. The sampler draws uniformly from
layouts with the remaining mine count and rejects any draw that disagrees with
a visible clue. It tries up to 256 draws and stops at 24 accepted layouts.
It keeps the existing guess if fewer than 12 layouts are accepted or if no
candidate has more sampled zero-clue outcomes. A zero clue can reveal a
connected area in a single click. The CSP handles forced moves and constrained
guesses in both runs.

Run from `4_generalization_branch/code` with Java and Python available.

```sh
python3 -m random_boards.compare_lookahead \
  --manifest ../results/07_random_boards/development_v1 --placements 25
```

Timing measures elapsed time inside the Java worker. Per-guess timing includes
calls that fell back to the original guess. The JSON reports paired gains and
losses for every size and density stratum. The frozen validation and test
splits were held out.

## Development results

| Board size and density | Games | CSP win rate | Lookahead win rate | CSP ms/game | Lookahead ms/game |
|---|---:|---:|---:|---:|---:|
| small, easy | 2,000 | 74.15% | 74.60% | 0.045 | 0.138 |
| small, medium | 2,000 | 50.90% | 50.40% | 0.053 | 0.205 |
| small, hard | 2,000 | 23.35% | 23.75% | 0.060 | 0.245 |
| small, extreme | 2,000 | 5.30% | 5.35% | 0.075 | 0.262 |
| medium, easy | 2,000 | 80.60% | 80.35% | 0.126 | 0.427 |
| medium, medium | 2,000 | 52.25% | 52.05% | 0.137 | 0.642 |
| medium, hard | 2,000 | 16.85% | 17.00% | 0.186 | 0.800 |
| medium, extreme | 2,000 | 1.25% | 1.15% | 0.142 | 0.746 |
| large, easy | 2,000 | 87.55% | 87.95% | 0.268 | 0.406 |
| large, medium | 2,000 | 57.15% | 56.55% | 0.307 | 0.926 |
| large, hard | 2,000 | 15.80% | 16.40% | 0.407 | 1.551 |
| large, extreme | 2,000 | 0.20% | 0.25% | 0.573 | 1.961 |
| Overall | 24,000 | 38.78% | 38.82% | 0.198 | 0.692 |

Lookahead won 335 games that CSP lost and lost 326 games that CSP won. It changed 7,994 of 45,299 guesses passed to the sampler. The sampler averaged 0.261 ms per call.
