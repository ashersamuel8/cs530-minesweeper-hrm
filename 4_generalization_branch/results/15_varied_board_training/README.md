# Does extra training on varied boards help? (Q5)

Two copies of HRM-Medium (trained on rectangles only) each received 20,000 more updates at the same learning rate.
B continued on the five rectangular boards. C trained on the varied boards in `../08_generalization_v1` (rectangles,
rings, crosses, L shapes, ellipses and irregular growth, in many sizes and mine densities). No solver is used.

## Held-out test (24,000 games, 1,200 layouts, played once per model after registration)

| Boards | Games | Before (A) | More rectangles (B) | Varied boards (C) | CSP solver | C minus B (95% interval) |
|---|---:|---:|---:|---:|---:|---:|
| **All** | 24,000 | 9.4% | 10.8% | **17.4%** | 22.4% | **+6.6 (5.7 to 7.6)** |
| Rectangles | 5,060 | 23.9% | 24.5% | 24.3% | 30.1% | -0.2 (-1.7 to 1.5) |
| Structured shapes | 5,020 | 14.3% | 17.2% | 23.5% | 28.6% | +6.4 (4.6 to 8.2) |
| Irregular growth | 5,120 | 5.1% | 7.2% | 20.7% | 25.3% | +13.5 (11.3 to 15.9) |
| Randomly carved (in neither training set) | 8,800 | 0.9% | 1.4% | 8.0% | 12.7% | +6.6 (5.1 to 8.2) |

Validation (2,400 games): A 23.8%, B 28.2%, C 40.3%, CSP solver 45.5%.

Differences are in percentage points, paired by game. Intervals resample whole layouts.

## Repeat (`repeat/`)

Han ran the same training and tests separately on an RTX A4500. The main table above uses Sachan's runs.

| Boards | B | C | C minus B (95% interval) |
|---|---:|---:|---:|
| **All** | 10.8% | **17.8%** | **+7.0 (6.1 to 7.9)** |
| Rectangles | 23.5% | 25.6% | +2.0 (0.7 to 3.5) |
| Structured shapes | 17.3% | 23.9% | +6.6 (4.8 to 8.5) |
| Irregular growth | 8.0% | 20.4% | +12.4 (10.3 to 14.8) |
| Randomly carved | 1.4% | 8.2% | +6.8 (5.3 to 8.5) |

Validation: B 27.3%, C 41.5%. C's tested model is from update 13,000.

## Limits

- Two training runs per arm, both with random seed 0, so they don't measure variation across seeds.
- C trained 96 boards at a time. B's trainer uses 32 to 256, depending on board size.
- C's tested model is its best of 20 validation checks (update 12,000). B's is its final one.
- C's boards also vary in size and mine density, so the overall gain is not only about shape.

Trained and tested by Sachan (jobs 2097250, 2097251, 2097255, 2097256). Model A's games are in
`../14_value_network_generalization/hrm_alone`, the solver's in `../08_generalization_v1`. Model files are not included.
