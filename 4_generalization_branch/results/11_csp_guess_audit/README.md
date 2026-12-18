# Baseline CSP guess audit

The instrumented solver replayed all 24,000 development games. Every game's
status, probe count, invalid action count, and remaining safe cells matched
the archived baseline run.

| Move that ended the game | Losses | Share of losses |
|---|---:|---:|
| Unconstrained guess | 8,829 | 60.1% |
| Ordinary constrained guess | 3,408 | 23.2% |
| Closed-component guess | 2,456 | 16.7% |

The closed-component category is the solver's special case for isolated
constraints where surviving the guess does not give it new information
about the rest of the board.

Of 16,040 ordinary constrained guesses, 12,110 had another constrained
candidate within five percentage points of the chosen cell's estimated
mine probability. Of the 3,408 fatal guesses in this category, 2,779 had a
near tie and 2,576 had a tie within the solver's floating-point tolerance.
These counts describe available alternatives before the move. They do
not measure whether taking an alternative would have won.

Run from `4_generalization_branch/code`.

```sh
python3 -m random_boards.audit_guesses \
  --manifest ../results/07_random_boards/development_v1 \
  --baseline ../results/07_random_boards/csp_full/games.jsonl
```

## Development comparison

The frontier policy only reranks ordinary constrained candidates tied within
the CSP's floating-point tolerance. It uses the existing bounded sampler
to estimate how many covered cells a surviving click could immediately
prove safe. The score uses the hypothetical clue directly and compares its
neighbor set with each visible clue's neighbor set. Equal mine counts in
nested sets prove the extra cells safe. The policy uses the baseline move
if it cannot collect enough compatible layouts or cannot improve the score.

```sh
python3 -m random_boards.compare_lookahead --frontier --placements 25 \
  --manifest ../results/07_random_boards/development_v1
```

| Policy | Wins | Win rate | Mean ms/game |
|---|---:|---:|---:|
| Baseline CSP | 9,307 | 38.78% | 0.191 |
| Frontier lookahead | 9,319 | 38.83% | 0.395 |

The policy collected enough layout samples at 1,505 of
16,333 ordinary constrained guesses and changed
989 moves. It turned 84 losses into wins
and 72 wins into losses. The frozen test set was held out.
See [frontier.json](frontier.json) for results by size and density.
