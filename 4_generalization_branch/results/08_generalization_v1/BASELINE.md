# CSP baseline on frozen generalization v1

All 14 unit/integration tests passed. Acceptance checked every saved evaluation game against independent Java/Python clue and opening-expansion implementations. The D4 leakage audit, shape/placement seed replay, exact quotas and resumable balanced training sampling passed. Frozen data hashes were rechecked after benchmarking.

| Split | Mask entries | Games | Wins | Win rate | Mask bootstrap 95% CI |
|---|---:|---:|---:|---:|---|
| Validation | 120 | 2400 | 1093 | 45.54% | 39.17%–52.12% |
| Held-out test | 1200 | 24000 | 5371 | 22.38% | 20.77%–23.70% |

Smoke gates: 72 validation games and 432 test games, covering all 18 test suites. All 26,400 full-baseline games completed; zero errors, timeouts or invalid-cell actions. A 10-second deadline applied to each game.

## Held-out suites

| Size regime | Density regime | Shape regime | Games | Win rate | Mask bootstrap 95% CI |
|---|---|---|---:|---:|---|
| familiar | familiar | familiar | 2400 | 45.79% | 39.29%–52.46% |
| familiar | familiar | carving | 2400 | 25.75% | 19.71%–32.21% |
| familiar | interior | familiar | 2400 | 30.46% | 27.67%–33.17% |
| familiar | interior | carving | 800 | 15.50% | 10.62%–21.12% |
| familiar | extrapolation | familiar | 2400 | 1.54% | 0.83%–2.42% |
| familiar | extrapolation | carving | 800 | 0.12% | 0.00%–0.38% |
| interior | familiar | familiar | 2400 | 47.42% | 41.42%–54.62% |
| interior | familiar | carving | 800 | 16.38% | 8.12%–24.75% |
| interior | interior | familiar | 800 | 30.50% | 25.50%–35.12% |
| interior | interior | carving | 800 | 7.88% | 4.25%–12.00% |
| interior | extrapolation | familiar | 800 | 0.62% | 0.12%–1.25% |
| interior | extrapolation | carving | 800 | 0.00% | 0.00%–0.00% |
| extrapolation | familiar | familiar | 2400 | 36.71% | 30.21%–43.00% |
| extrapolation | familiar | carving | 800 | 17.38% | 10.25%–25.75% |
| extrapolation | interior | familiar | 800 | 14.37% | 10.00%–19.38% |
| extrapolation | interior | carving | 800 | 5.62% | 2.62%–9.12% |
| extrapolation | extrapolation | familiar | 800 | 0.00% | 0.00%–0.00% |
| extrapolation | extrapolation | carving | 800 | 0.00% | 0.00%–0.00% |

Familiar sizes: 5–40 except 17, 23 and 31. Interior sizes: at least one of those three dimensions, both dimensions ≤40. Extrapolated sizes: at least one dimension 41–50, neither dimension interior-held-out.

Familiar density: [5%,19%) or [21%,27%). Interior density: [19%,21%). Extrapolated density: [27%,30%]. Familiar shape methods: rectangle, growth and structured; held-out method: carving.

Bootstrap intervals use 1,000 resamples of complete mask entries within each suite. Rectangle geometry can repeat under the agreed exception; placements remain separate. These are results for this sampled distribution, not guarantees over every board. Individual zero-win suites do not imply zero underlying win probability.

The overall test average is not directly comparable with the previous development average: suite allocation and densities differ. No neural results have been used to select configurations or settings. Numerical neural performance/runtime targets remain to be agreed before training.

Existing checkpoints saw ~20.5–20.6% densities and are not compliant warm starts for the primary interior-density generalization experiment. Use fresh or audited compliant initialization.

Full details: [validation](csp_validation_full/report.md), [test](csp_test_full/report.md), [acceptance](acceptance.json), [protocol](../../code/random_boards/PROTOCOL.md).
