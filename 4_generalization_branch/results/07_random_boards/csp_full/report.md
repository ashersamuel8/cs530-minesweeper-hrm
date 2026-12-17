# Masked CSP development benchmark

Games: 24000

Wins: 9307; win rate: 38.78%; completion rate: 100.00%.

Outcomes: {"mine_loss": 14693, "win": 9307}

Mean wall time: 0.286 ms/game; p99: 1.259 ms; maximum: 444.136 ms.

## By mode

| Group | Games | Win rate |
|---|---:|---:|
| easy | 6000 | 80.77% |
| extreme | 6000 | 2.25% |
| hard | 6000 | 18.67% |
| medium | 6000 | 53.43% |

## By size

| Group | Games | Win rate |
|---|---:|---:|
| large | 8000 | 40.17% |
| medium | 8000 | 37.74% |
| small | 8000 | 38.42% |

## By method

| Group | Games | Win rate |
|---|---:|---:|
| carving | 6000 | 20.85% |
| growth | 6000 | 41.05% |
| rectangle | 6000 | 48.68% |
| structured | 6000 | 44.53% |

## Full strata

| Size / density / method | Games | Win rate | Completed | Timeouts | Errors |
|---|---:|---:|---:|---:|---:|
| small/easy/rectangle | 500 | 92.8% | 100.0% | 0 | 0 |
| small/easy/growth | 500 | 90.6% | 100.0% | 0 | 0 |
| small/easy/carving | 500 | 35.0% | 100.0% | 0 | 0 |
| small/easy/structured | 500 | 78.2% | 100.0% | 0 | 0 |
| small/medium/rectangle | 500 | 65.0% | 100.0% | 0 | 0 |
| small/medium/growth | 500 | 68.6% | 100.0% | 0 | 0 |
| small/medium/carving | 500 | 18.6% | 100.0% | 0 | 0 |
| small/medium/structured | 500 | 51.4% | 100.0% | 0 | 0 |
| small/hard/rectangle | 500 | 36.2% | 100.0% | 0 | 0 |
| small/hard/growth | 500 | 24.8% | 100.0% | 0 | 0 |
| small/hard/carving | 500 | 5.6% | 100.0% | 0 | 0 |
| small/hard/structured | 500 | 26.8% | 100.0% | 0 | 0 |
| small/extreme/rectangle | 500 | 9.2% | 100.0% | 0 | 0 |
| small/extreme/growth | 500 | 5.6% | 100.0% | 0 | 0 |
| small/extreme/carving | 500 | 0.2% | 100.0% | 0 | 0 |
| small/extreme/structured | 500 | 6.2% | 100.0% | 0 | 0 |
| medium/easy/rectangle | 500 | 95.6% | 100.0% | 0 | 0 |
| medium/easy/growth | 500 | 86.6% | 100.0% | 0 | 0 |
| medium/easy/carving | 500 | 46.8% | 100.0% | 0 | 0 |
| medium/easy/structured | 500 | 93.4% | 100.0% | 0 | 0 |
| medium/medium/rectangle | 500 | 70.8% | 100.0% | 0 | 0 |
| medium/medium/growth | 500 | 56.0% | 100.0% | 0 | 0 |
| medium/medium/carving | 500 | 16.2% | 100.0% | 0 | 0 |
| medium/medium/structured | 500 | 66.0% | 100.0% | 0 | 0 |
| medium/hard/rectangle | 500 | 29.0% | 100.0% | 0 | 0 |
| medium/hard/growth | 500 | 14.8% | 100.0% | 0 | 0 |
| medium/hard/carving | 500 | 3.8% | 100.0% | 0 | 0 |
| medium/hard/structured | 500 | 19.8% | 100.0% | 0 | 0 |
| medium/extreme/rectangle | 500 | 2.8% | 100.0% | 0 | 0 |
| medium/extreme/growth | 500 | 1.4% | 100.0% | 0 | 0 |
| medium/extreme/carving | 500 | 0.2% | 100.0% | 0 | 0 |
| medium/extreme/structured | 500 | 0.6% | 100.0% | 0 | 0 |
| large/easy/rectangle | 500 | 95.0% | 100.0% | 0 | 0 |
| large/easy/growth | 500 | 82.8% | 100.0% | 0 | 0 |
| large/easy/carving | 500 | 77.6% | 100.0% | 0 | 0 |
| large/easy/structured | 500 | 94.8% | 100.0% | 0 | 0 |
| large/medium/rectangle | 500 | 72.0% | 100.0% | 0 | 0 |
| large/medium/growth | 500 | 46.4% | 100.0% | 0 | 0 |
| large/medium/carving | 500 | 36.0% | 100.0% | 0 | 0 |
| large/medium/structured | 500 | 74.2% | 100.0% | 0 | 0 |
| large/hard/rectangle | 500 | 15.6% | 100.0% | 0 | 0 |
| large/hard/growth | 500 | 14.6% | 100.0% | 0 | 0 |
| large/hard/carving | 500 | 10.2% | 100.0% | 0 | 0 |
| large/hard/structured | 500 | 22.8% | 100.0% | 0 | 0 |
| large/extreme/rectangle | 500 | 0.2% | 100.0% | 0 | 0 |
| large/extreme/growth | 500 | 0.4% | 100.0% | 0 | 0 |
| large/extreme/carving | 500 | 0.0% | 100.0% | 0 | 0 |
| large/extreme/structured | 500 | 0.2% | 100.0% | 0 | 0 |

Wilson intervals treat games as independent; placements sharing a mask are clustered. These descriptive intervals do not quantify generalization to new mask distributions.

Wall times include board initialization and protocol overhead; timeouts are censored.

Shape-method averages also reflect within-bin size/density variation; they are not controlled causal comparisons of geometry alone.
