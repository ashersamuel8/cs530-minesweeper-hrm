# Masked CSP development benchmark

Games: 96

Wins: 38; win rate: 39.58%; completion rate: 100.00%.

Outcomes: {"mine_loss": 58, "win": 38}

Mean wall time: 1.023 ms/game; p99: 14.835 ms; maximum: 14.835 ms.

## By mode

| Group | Games | Win rate |
|---|---:|---:|
| easy | 24 | 79.17% |
| extreme | 24 | 0.00% |
| hard | 24 | 16.67% |
| medium | 24 | 62.50% |

## By size

| Group | Games | Win rate |
|---|---:|---:|
| large | 32 | 37.50% |
| medium | 32 | 37.50% |
| small | 32 | 43.75% |

## By method

| Group | Games | Win rate |
|---|---:|---:|
| carving | 24 | 12.50% |
| growth | 24 | 37.50% |
| rectangle | 24 | 50.00% |
| structured | 24 | 58.33% |

## Full strata

| Size / density / method | Games | Win rate | Completed | Timeouts | Errors |
|---|---:|---:|---:|---:|---:|
| small/easy/rectangle | 2 | 100.0% | 100.0% | 0 | 0 |
| small/easy/growth | 2 | 100.0% | 100.0% | 0 | 0 |
| small/easy/carving | 2 | 50.0% | 100.0% | 0 | 0 |
| small/easy/structured | 2 | 100.0% | 100.0% | 0 | 0 |
| small/medium/rectangle | 2 | 50.0% | 100.0% | 0 | 0 |
| small/medium/growth | 2 | 100.0% | 100.0% | 0 | 0 |
| small/medium/carving | 2 | 0.0% | 100.0% | 0 | 0 |
| small/medium/structured | 2 | 100.0% | 100.0% | 0 | 0 |
| small/hard/rectangle | 2 | 0.0% | 100.0% | 0 | 0 |
| small/hard/growth | 2 | 0.0% | 100.0% | 0 | 0 |
| small/hard/carving | 2 | 0.0% | 100.0% | 0 | 0 |
| small/hard/structured | 2 | 100.0% | 100.0% | 0 | 0 |
| small/extreme/rectangle | 2 | 0.0% | 100.0% | 0 | 0 |
| small/extreme/growth | 2 | 0.0% | 100.0% | 0 | 0 |
| small/extreme/carving | 2 | 0.0% | 100.0% | 0 | 0 |
| small/extreme/structured | 2 | 0.0% | 100.0% | 0 | 0 |
| medium/easy/rectangle | 2 | 100.0% | 100.0% | 0 | 0 |
| medium/easy/growth | 2 | 100.0% | 100.0% | 0 | 0 |
| medium/easy/carving | 2 | 0.0% | 100.0% | 0 | 0 |
| medium/easy/structured | 2 | 100.0% | 100.0% | 0 | 0 |
| medium/medium/rectangle | 2 | 100.0% | 100.0% | 0 | 0 |
| medium/medium/growth | 2 | 50.0% | 100.0% | 0 | 0 |
| medium/medium/carving | 2 | 0.0% | 100.0% | 0 | 0 |
| medium/medium/structured | 2 | 100.0% | 100.0% | 0 | 0 |
| medium/hard/rectangle | 2 | 50.0% | 100.0% | 0 | 0 |
| medium/hard/growth | 2 | 0.0% | 100.0% | 0 | 0 |
| medium/hard/carving | 2 | 0.0% | 100.0% | 0 | 0 |
| medium/hard/structured | 2 | 0.0% | 100.0% | 0 | 0 |
| medium/extreme/rectangle | 2 | 0.0% | 100.0% | 0 | 0 |
| medium/extreme/growth | 2 | 0.0% | 100.0% | 0 | 0 |
| medium/extreme/carving | 2 | 0.0% | 100.0% | 0 | 0 |
| medium/extreme/structured | 2 | 0.0% | 100.0% | 0 | 0 |
| large/easy/rectangle | 2 | 50.0% | 100.0% | 0 | 0 |
| large/easy/growth | 2 | 50.0% | 100.0% | 0 | 0 |
| large/easy/carving | 2 | 100.0% | 100.0% | 0 | 0 |
| large/easy/structured | 2 | 100.0% | 100.0% | 0 | 0 |
| large/medium/rectangle | 2 | 100.0% | 100.0% | 0 | 0 |
| large/medium/growth | 2 | 50.0% | 100.0% | 0 | 0 |
| large/medium/carving | 2 | 0.0% | 100.0% | 0 | 0 |
| large/medium/structured | 2 | 100.0% | 100.0% | 0 | 0 |
| large/hard/rectangle | 2 | 50.0% | 100.0% | 0 | 0 |
| large/hard/growth | 2 | 0.0% | 100.0% | 0 | 0 |
| large/hard/carving | 2 | 0.0% | 100.0% | 0 | 0 |
| large/hard/structured | 2 | 0.0% | 100.0% | 0 | 0 |
| large/extreme/rectangle | 2 | 0.0% | 100.0% | 0 | 0 |
| large/extreme/growth | 2 | 0.0% | 100.0% | 0 | 0 |
| large/extreme/carving | 2 | 0.0% | 100.0% | 0 | 0 |
| large/extreme/structured | 2 | 0.0% | 100.0% | 0 | 0 |

Wilson intervals treat games as independent; placements sharing a mask are clustered. These descriptive intervals do not quantify generalization to new mask distributions.

Wall times include board initialization and protocol overhead; timeouts are censored.

Shape-method averages also reflect within-bin size/density variation; they are not controlled causal comparisons of geometry alone.
