# Masked CSP benchmark

Games: 72

Wins: 38; win rate: 52.78%; completion rate: 100.00%.

Outcomes: {"mine_loss": 34, "win": 38}

Mean wall time: 1.067 ms/game; p99: 17.291 ms; maximum: 17.291 ms.

Mask-clustered 95% bootstrap interval: 38.89%–66.67%.

## By suite

| Suite | Games | Win rate | Mask bootstrap 95% CI |
|---|---:|---:|---|
| validation | 72 | 52.78% | 38.89%–66.67% |

## By mode

| Group | Games | Win rate |
|---|---:|---:|
| easy | 18 | 100.00% |
| extreme | 18 | 0.00% |
| hard | 18 | 33.33% |
| medium | 18 | 77.78% |

## By size

| Group | Games | Win rate |
|---|---:|---:|
| large | 24 | 58.33% |
| medium | 24 | 50.00% |
| small | 24 | 50.00% |

## By method

| Group | Games | Win rate |
|---|---:|---:|
| growth | 24 | 50.00% |
| rectangle | 24 | 58.33% |
| structured | 24 | 50.00% |

## Full strata

| Size / density / method | Games | Win rate | Completed | Timeouts | Errors |
|---|---:|---:|---:|---:|---:|
| medium/hard/growth | 2 | 50.0% | 100.0% | 0 | 0 |
| small/extreme/structured | 2 | 0.0% | 100.0% | 0 | 0 |
| large/easy/growth | 2 | 100.0% | 100.0% | 0 | 0 |
| medium/medium/growth | 2 | 0.0% | 100.0% | 0 | 0 |
| large/easy/structured | 2 | 100.0% | 100.0% | 0 | 0 |
| medium/easy/structured | 2 | 100.0% | 100.0% | 0 | 0 |
| medium/hard/structured | 2 | 0.0% | 100.0% | 0 | 0 |
| medium/hard/rectangle | 2 | 50.0% | 100.0% | 0 | 0 |
| large/medium/growth | 2 | 100.0% | 100.0% | 0 | 0 |
| small/easy/growth | 2 | 100.0% | 100.0% | 0 | 0 |
| large/hard/growth | 2 | 50.0% | 100.0% | 0 | 0 |
| small/extreme/growth | 2 | 0.0% | 100.0% | 0 | 0 |
| large/hard/rectangle | 2 | 50.0% | 100.0% | 0 | 0 |
| small/hard/growth | 2 | 0.0% | 100.0% | 0 | 0 |
| medium/medium/structured | 2 | 100.0% | 100.0% | 0 | 0 |
| medium/extreme/rectangle | 2 | 0.0% | 100.0% | 0 | 0 |
| small/extreme/rectangle | 2 | 0.0% | 100.0% | 0 | 0 |
| medium/medium/rectangle | 2 | 100.0% | 100.0% | 0 | 0 |
| large/easy/rectangle | 2 | 100.0% | 100.0% | 0 | 0 |
| medium/extreme/growth | 2 | 0.0% | 100.0% | 0 | 0 |
| medium/extreme/structured | 2 | 0.0% | 100.0% | 0 | 0 |
| large/extreme/growth | 2 | 0.0% | 100.0% | 0 | 0 |
| small/medium/structured | 2 | 50.0% | 100.0% | 0 | 0 |
| medium/easy/rectangle | 2 | 100.0% | 100.0% | 0 | 0 |
| small/hard/structured | 2 | 50.0% | 100.0% | 0 | 0 |
| large/extreme/rectangle | 2 | 0.0% | 100.0% | 0 | 0 |
| large/extreme/structured | 2 | 0.0% | 100.0% | 0 | 0 |
| large/medium/rectangle | 2 | 100.0% | 100.0% | 0 | 0 |
| small/easy/structured | 2 | 100.0% | 100.0% | 0 | 0 |
| large/medium/structured | 2 | 50.0% | 100.0% | 0 | 0 |
| small/medium/growth | 2 | 100.0% | 100.0% | 0 | 0 |
| medium/easy/growth | 2 | 100.0% | 100.0% | 0 | 0 |
| small/hard/rectangle | 2 | 0.0% | 100.0% | 0 | 0 |
| large/hard/structured | 2 | 50.0% | 100.0% | 0 | 0 |
| small/medium/rectangle | 2 | 100.0% | 100.0% | 0 | 0 |
| small/easy/rectangle | 2 | 100.0% | 100.0% | 0 | 0 |

Wilson intervals treat games as independent; placements sharing a mask are clustered. Use mask_bootstrap_ci95 for mask-clustered uncertainty: 1,000 resamples of masks within suites, retaining all placements. Neither interval establishes generalization beyond the sampled distributions.

Wall times include board initialization and protocol overhead; timeouts are censored.

Shape-method averages also reflect within-bin size/density variation; they are not controlled causal comparisons of geometry alone.
