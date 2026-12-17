# Masked CSP benchmark

Games: 2400

Wins: 1093; win rate: 45.54%; completion rate: 100.00%.

Outcomes: {"mine_loss": 1307, "win": 1093}

Mean wall time: 0.350 ms/game; p99: 1.778 ms; maximum: 15.233 ms.

Mask-clustered 95% bootstrap interval: 39.17%–52.12%.

## By suite

| Suite | Games | Win rate | Mask bootstrap 95% CI |
|---|---:|---:|---|
| validation | 2400 | 45.54% | 39.17%–52.12% |

## By mode

| Group | Games | Win rate |
|---|---:|---:|
| easy | 620 | 89.35% |
| extreme | 580 | 8.79% |
| hard | 620 | 21.61% |
| medium | 580 | 61.03% |

## By size

| Group | Games | Win rate |
|---|---:|---:|
| large | 800 | 46.12% |
| medium | 820 | 46.46% |
| small | 780 | 43.97% |

## By method

| Group | Games | Win rate |
|---|---:|---:|
| growth | 860 | 41.51% |
| rectangle | 740 | 51.89% |
| structured | 800 | 44.00% |

## Full strata

| Size / density / method | Games | Win rate | Completed | Timeouts | Errors |
|---|---:|---:|---:|---:|---:|
| medium/hard/growth | 80 | 23.8% | 100.0% | 0 | 0 |
| small/extreme/structured | 80 | 10.0% | 100.0% | 0 | 0 |
| large/easy/growth | 80 | 87.5% | 100.0% | 0 | 0 |
| medium/medium/growth | 80 | 38.8% | 100.0% | 0 | 0 |
| large/easy/structured | 80 | 91.2% | 100.0% | 0 | 0 |
| medium/easy/structured | 80 | 91.2% | 100.0% | 0 | 0 |
| medium/hard/structured | 80 | 18.8% | 100.0% | 0 | 0 |
| medium/hard/rectangle | 80 | 47.5% | 100.0% | 0 | 0 |
| large/medium/growth | 80 | 55.0% | 100.0% | 0 | 0 |
| small/easy/growth | 80 | 83.8% | 100.0% | 0 | 0 |
| large/hard/growth | 80 | 15.0% | 100.0% | 0 | 0 |
| small/extreme/growth | 80 | 21.2% | 100.0% | 0 | 0 |
| large/hard/rectangle | 60 | 28.3% | 100.0% | 0 | 0 |
| small/hard/growth | 60 | 10.0% | 100.0% | 0 | 0 |
| medium/medium/structured | 60 | 65.0% | 100.0% | 0 | 0 |
| medium/extreme/rectangle | 60 | 10.0% | 100.0% | 0 | 0 |
| small/extreme/rectangle | 60 | 20.0% | 100.0% | 0 | 0 |
| medium/medium/rectangle | 60 | 81.7% | 100.0% | 0 | 0 |
| large/easy/rectangle | 60 | 88.3% | 100.0% | 0 | 0 |
| medium/extreme/growth | 60 | 0.0% | 100.0% | 0 | 0 |
| medium/extreme/structured | 60 | 6.7% | 100.0% | 0 | 0 |
| large/extreme/growth | 60 | 3.3% | 100.0% | 0 | 0 |
| small/medium/structured | 60 | 50.0% | 100.0% | 0 | 0 |
| medium/easy/rectangle | 60 | 93.3% | 100.0% | 0 | 0 |
| small/hard/structured | 60 | 10.0% | 100.0% | 0 | 0 |
| large/extreme/rectangle | 60 | 0.0% | 100.0% | 0 | 0 |
| large/extreme/structured | 60 | 3.3% | 100.0% | 0 | 0 |
| large/medium/rectangle | 60 | 80.0% | 100.0% | 0 | 0 |
| small/easy/structured | 60 | 90.0% | 100.0% | 0 | 0 |
| large/medium/structured | 60 | 60.0% | 100.0% | 0 | 0 |
| small/medium/growth | 60 | 63.3% | 100.0% | 0 | 0 |
| medium/easy/growth | 60 | 85.0% | 100.0% | 0 | 0 |
| small/hard/rectangle | 60 | 15.0% | 100.0% | 0 | 0 |
| large/hard/structured | 60 | 20.0% | 100.0% | 0 | 0 |
| small/medium/rectangle | 60 | 65.0% | 100.0% | 0 | 0 |
| small/easy/rectangle | 60 | 95.0% | 100.0% | 0 | 0 |

Wilson intervals treat games as independent; placements sharing a mask are clustered. Use mask_bootstrap_ci95 for mask-clustered uncertainty: 1,000 resamples of masks within suites, retaining all placements. Neither interval establishes generalization beyond the sampled distributions.

Wall times include board initialization and protocol overhead; timeouts are censored.

Shape-method averages also reflect within-bin size/density variation; they are not controlled causal comparisons of geometry alone.
