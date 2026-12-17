# HRM and TRM agents for Minesweeper: project report

Archive of everything produced in this project (October-November 2026): code, Kaggle notebooks, two continuation runs
on an RTX 4090, every result file and log that was kept, a rerun of the classical solvers, speed benchmarks, and the
trained models.

## Headline findings

1. **Best neural agent: HRM medium (5.7M parameters) after 7.3 training hours.** That's 5 h on a Kaggle T4, then
   2.3 h on an RTX 4090 with 30% of training games driven by the agent itself.
   - Win rates (1,500-3,000 games per board): beginner 8×8 79.9%, beginner 9×9 89.9%, intermediate 16×16 76.8%,
     intermediate 15×13 45.1%, expert 31.5%.
   - Another 12 hours of training (3 million more updates) didn't beat it. The run kept the starting weights
     (section 4.2).
2. **The classical CSP solver (Studholme, 2001) is still slightly better overall, but only on beginner and expert.**
   - We reran CSP under the same rules as our agents: 81.2% / 91.5% / 76.3% / 45.1% / 34.4% (8×8 / 9×9 / 16×16 /
     15×13 / expert). That confirms the numbers from the paper (~80 / ~44 / ~34%).
   - Best HRM vs CSP:
     - Level on both intermediate boards: 76.8% vs 76.3%, and 45.1% vs 45.1%.
     - 1-2 points behind on beginner.
     - About 3 points behind on expert: 31.5% (95% interval 29.2-33.9%) vs 34.4%.
   - The beginner and expert gaps are at the edge of statistical significance.
3. **The CSP solver is also thousands of times faster.** It plays an expert game in 0.34 ms on
   one CPU core. HRM medium needs about 4.4 s per expert game on the same CPU, or about 63 ms per game when many
   games run in parallel on a T4 GPU.
4. **The neural agents clearly beat the bandit approach.** Its best agents scored 77.0% / 57.9% / 4.1% (beginner /
   intermediate / expert). The best HRM is level on beginner and well ahead on intermediate and expert.
5. **HRM beat TRM at equal size and equal training time.** Each TRM update cost about 2.5× more. Per update both
   learned at about the same rate, so TRM needed 2-2.5× longer to reach the same accuracy.
6. **The smaller model reached the same level with far less compute.**
   - After 5 hours on a T4, the 5.7M model beat the 22.6M model on intermediate and expert, because it made 2.7×
     more updates.
   - After about 19 hours, the large model had nearly caught up: within 2 points of the best medium model on every
     board, including the three boards neither model trained on.
   - Large took about 2.6× more training time than medium to get there.
   - The runs also differed in more than size (medium trained partly on its own games), so this isn't a clean size
     comparison.
7. **Gains from more training flattened out.**
   - From 5 to 7.3 hours (about 4× the updates), expert rose from 21.6% to about 27-29% (large) and from 25.2% to
     31.5% (medium).
   - The next 12 hours gave medium nothing measurable. Large gained a few points, mostly during the final learning-rate
     cool-down.
   - Expert win rates settled at about 30-32%, 2-4 points short of CSP.
8. **Averaging the weights helped a lot; extra thinking at play time didn't.** Keeping a running average of the
   weights (EMA) nearly doubled expert win rates. Doubling the refinement passes per move, or requiring more
   confidence before opening cells, made no measurable difference.

## 1. Background

- **Starting point:** HRM-Agent (Dang & Rawlinson, 2025, arXiv:2510.22832). It adapts the Hierarchical Reasoning
  Model (Wang et al., 2025) to reinforcement learning and carries its internal state from one step to the next.
- **Added later:** the Tiny Recursive Model (TRM; Jolicoeur-Martineau, 2025, arXiv:2510.04871). It replaces HRM's two
  networks with one shared network and backpropagates through its whole last reasoning pass.
- **Classical baselines from the original question:**
  - the CSP solver from *Minesweeper as a Constraint Satisfaction Problem* (Chris Studholme, 2001),
  - a multi-armed-bandit paper's "greedy agents" (Table III in the original screenshot). The source paper wasn't
    identified, and its table doesn't state board sizes.

## 2. Rules and boards

- **Boards (width × height / mines):** beginner 8×8/10 (the CSP paper) and 9×9/10 (Windows); intermediate 16×16/40
  (Windows) and 15×13/40 (the CSP paper); expert 30×16/99.
- **First click:** the top-left corner, which is never a mine (the CSP paper's "standard rules"). A game is won when
  every safe cell is open.
- **Classical reruns:** they use the same first-click-safe rule. CSP also opens in a corner; Equation and SinglePoint
  open on a random cell.

## 3. The agents ([`code/minesweeper_rm.py`](code/minesweeper_rm.py), [`code/trm.py`](code/trm.py), [`code/models_common.py`](code/models_common.py))

**Shared by HRM and TRM**
- **Input:** 12 values per cell (one for each number 0-8, plus covered, on-board, and the board's remaining mine
  density).
- **Network blocks:** residual blocks made of 3×3 convolutions, each with a board-wide summary added in and a
  normalisation step (RMSNorm). Being convolutional, one model plays any board size.
- **Refinement passes:** 2 per move, each with its own training update ("deep supervision").
- **Memory between moves:** the internal state is carried from one move to the next within a game (HRM-Agent's "carry Z").
- **Output:** a small two-layer head predicts the probability that each cell is a mine. It is trained against the
  true mine positions. This equals a one-step action value (Q-learning with γ = 0), learned for every cell at once.
- **Weights used for evaluation:** a running average of the weights (EMA, decay 0.999). After training, the script
  keeps whichever plays better: the averaged weights or the live ones.
  - The RTX 4090 continuations used decay 0.9995 and also kept a slower average (0.9999).
  - The second continuation also offered the best-validation snapshot and the starting weights, and kept the one with
    the highest mean win rate on a fixed set of 1,000 games per board.
  - Large ended up with the slow average. Medium ended up with the 0.9995 average from the first continuation, kept
    as the starting weights by the second.
- **How it plays:** open every cell with a predicted mine chance under 0.2%. If there are none, open the single safest cell.
- **Training data:**
  - games on five board sizes, driven by a helper that clicks random safe cells (85% of clicks on the edge of the
    revealed area);
  - cells on that edge count 4× in the loss;
  - an option lets the agent drive some of its own games. It trained worse in short tests, but HRM medium's RTX 4090
    continuations used it for 30% of games. Those runs had no control without it, so its effect there is unmeasured.

**How HRM and TRM differ**
- **HRM:** separate high-level (H) and low-level (L) modules. Each pass runs 2 cycles of (2 L-steps, then 1 H-step).
  Training uses HRM's shortcut, where only the final L and H steps get gradients.
- **TRM:** one shared network. Each pass runs 2 recursions; each recursion updates the hidden state 3 times, then the
  answer once. Training backpropagates through the whole last recursion.

**Sizes**
- 22.6M HRM: 384 channels, 4 blocks per module.
- 5.7M HRM: 192 channels.
- 21.2M TRM: one 2-block network, 736 channels.
- CPU prototype ([`prototype/hrm_minesweeper_cpu_prototype.py`](prototype/hrm_minesweeper_cpu_prototype.py)): a simpler 41.6K
  HRM. No board-wide summary, one update per move, no weight averaging.

## 4. Results

### 4.1 Win rates on the standard boards

| Board | HRM tiny 41.6K (3.5 min CPU) | HRM 22.6M (30 min) | TRM 21.2M (30 min) | HRM large 22.6M (5 h) | HRM medium 5.7M (5 h) | CSP (our rerun) | Equation (our rerun) | SinglePoint (our rerun) | CSP (paper) | Bandit (paper) |
|---|---|---|---|---|---|---|---|---|---|---|
| Beginner 8×8/10 | 72.5% | 73.5% | 61.7% | 78.2% | 76.6% | 81.2% | 71.7% | 40.2% | ~80% | 77.0% |
| Beginner 9×9/10 | 84.3% | 87.7% | 79.9% | 89.1% | 88.4% | 91.5% | 82.0% | 66.1% | – | – |
| Intermediate 16×16/40 | 55.2% | 59.5% | 36.8% | 68.2% | 71.4% | 76.3% | 64.0% | 30.9% | – | 57.9% |
| Intermediate 15×13/40 | 18.3% | 19.9% | 5.9% | 36.2% | 40.8% | 45.1% | 37.0% | 3.1% | ~44% | – |
| Expert 30×16/99 | 7.3% | 4.3% | 0.5% | 21.6% | 25.2% | 34.4% | 26.5% | 0.5% | ~34% | 4.1% |

**Notes on this table**
- **Sample sizes:** 1,000-6,000 games per entry for the Kaggle models (95% intervals ±1-3 points) and 2,000 for the
  classical reruns (±2 points). "CSP (paper)" and "Bandit (paper)" are the published numbers from the original
  screenshots.
- **Bandit row placement:** the bandit table doesn't state board sizes, so its numbers are placed on the closest
  standard rows.
- **CPU prototype:** evaluated on 600-2,000 games per board.
- **Longer-trained models (7.3 h and 19 h):** not in this table; see section 4.2.

### 4.2 Continuation runs on an RTX 4090 (5 h → 7.3 h → about 19 h)

Both 5-hour models were trained further on one RTX 4090, in two stages. These were separate runs, not the prepared
Kaggle notebook 3 (section 7). Details are in [`results/07_4090_continue/`](results/07_4090_continue/) and
[`results/08_4090_continue_19h/`](results/08_4090_continue_19h/).

| | HRM large 22.6M | HRM medium 5.7M |
|---|---|---|
| Stage 07: extra training | 136 min, 201,488 updates | 141 min, 580,254 updates |
| Stage 08: extra training | 713 min, 1,054,316 updates | 731 min, 3,016,738 updates |
| Total updates (5 h → 7.3 h → 19 h) | 72,094 → 273,582 → 1,327,898 | 195,750 → 776,004 → 3,792,742 |
| Peak learning rate | 1e-4 in both stages (the 5-hour run used 3e-4) | 2e-4, then 6.9e-5 (the 5-hour run used 6e-4) |
| Games driven by the agent | 0% | 30% |
| Weights kept at the end | the 19.2-hour slow average | **the 7.3-hour weights**: stage 08 kept its starting point |

| Board | HRM large 5 h | HRM large 7.3 h ¹ | HRM large 19.2 h | HRM medium 5 h | HRM medium 7.3 h | CSP (our rerun) |
|---|---|---|---|---|---|---|
| Beginner 8×8/10 | 78.2% | 81.0% | 79.0% | 76.6% | 79.9% | 81.2% |
| Beginner 9×9/10 | 89.1% | 91.9% | 89.2% | 88.4% | 89.9% | 91.5% |
| Intermediate 16×16/40 | 68.2% | 70.5% | 75.0% | 71.4% | **76.8%** | 76.3% |
| Intermediate 15×13/40 | 36.2% | 44.8% | 44.9% | 40.8% | **45.1%** | 45.1% |
| Expert 30×16/99 | 21.6% | 26.6% | 30.1% | 25.2% | **31.5%** | 34.4% |

**Notes on this table**
- **Sample sizes:** the 7.3-hour medium and 19.2-hour large models used 3,000 games per beginner board, 2,000 per
  intermediate board and 1,500 for expert. The 95% intervals are ±1-2.4 points.
- **¹ Large at 7.3 hours** was scored only during stage 08's weight selection, on 1,000 games per board (±3 points).
  Stage 07's end-of-run plot showed 90.9% / 72.5% / 29.3% (9×9 / 16×16 / expert), the same within noise.
- **Medium at 7.3 hours** matches stage 07's plot as well: 90.4% / 77.0% / 33.7% there, all inside the intervals of
  the full evaluation above.
- **Medium after 19.5 hours** has no full evaluation, because it wasn't kept.
  - In selection, its best candidates scored within 1 point of the 7.3-hour weights on mean win rate (52.4% and
    51.2% vs 52.6%), which is a tie.
  - Selection played every candidate on the same games and kept the top scorer, so the winner's selection scores run
    high. Medium's 7.3-hour weights scored 36.0% on expert in selection but 31.5% in the independent final evaluation.
- **Comparison with CSP:**
  - The best HRM's gaps on 9×9 (-1.6 points) and expert (-2.9 points) are each about 1.9 standard errors, so they
    are borderline.
  - On both intermediate boards it is level.

### 4.3 Boards the models never trained on

| Board (never trained on) | HRM 22.6M (30 min) | TRM 21.2M (30 min) | HRM large (5 h) | HRM medium (5 h) | HRM large (19.2 h) | HRM medium (7.3 h) |
|---|---|---|---|---|---|---|
| Dense 16×16/50 | 21.5% | 7.0% | 40.9% | 43.9% | 50.5% | 52.3% |
| Expert-lite 30×16/80 | 34.3% | 12.5% | 53.3% | 55.6% | 61.2% | 61.0% |
| Large 24×24/90 | 44.1% | 18.2% | 58.1% | 61.1% | 68.9% | 68.3% |

The last two columns were evaluated on the RTX 4090 in stage 08, with 1,000 games each.

### 4.4 Extra board sizes, played on CPU after the 30-minute run (small samples)

| Board | Mine density | HRM 22.6M (30 min) | TRM 21.2M (30 min) |
|---|---|---|---|
| 5×5/4 | 16% | 70.8% (n=400) | 67.2% (n=320) |
| 6×6/6 | 17% | 72.1% (n=333) | 60.4% (n=111) |
| 9×9/5 | 6% | 99.7% (n=294) | 98.0% (n=98) |
| 9×9/15 | 19% | 57.1% (n=98) | 40.8% (n=49) |
| 9×9/20 | 25% | 15.3% (n=98) | 2.0% (n=49) |
| 12×12/22 | 15% | 63.0% (n=54) | 55.6% (n=27) |

Mine density drives difficulty: on the same 9×9 board, win rate falls from about 99% to 15% as the mines go from 5 to 20.

### 4.5 Learning curves

Curve points use the live weights; each "final" row uses whichever weights were picked after training (usually the
averaged ones).

**30-minute run (HRM vs TRM, same GPU type and clock):**

| Model | Training time | Updates | Beginner 9×9 | Intermediate 16×16 | Expert |
|---|---|---|---|---|---|
| HRM 22.6M | 6 min | 1,312 | 60.2% | 5.0% | 0.0% |
| HRM 22.6M | 12 min | 2,716 | 75.2% | 21.7% | 0.0% |
| HRM 22.6M | 18 min | 4,128 | 81.5% | 29.0% | 0.0% |
| HRM 22.6M | 24 min | 5,542 | 84.0% | 37.0% | 0.0% |
| HRM 22.6M **final (averaged weights)** | 30 min | 6,954 | 87.7% | 59.5% | 4.3% |
| TRM 21.2M | 6 min | 512 | 5.8% | 0.0% | 0.0% |
| TRM 21.2M | 12 min | 1,070 | 21.8% | 0.0% | 0.0% |
| TRM 21.2M | 18 min | 1,634 | 51.2% | 6.3% | 0.0% |
| TRM 21.2M | 24 min | 2,200 | 72.2% | 20.0% | 0.0% |
| TRM 21.2M **final (averaged weights)** | 30 min | 2,762 | 79.9% | 36.8% | 0.5% |

**5-hour run (HRM large vs medium):**

| Model | Training time | Updates | Beginner 9×9 | Intermediate 16×16 | Expert |
|---|---|---|---|---|---|
| HRM large | 0.5 h | 7,008 | 77.6% | 19.7% | 0.2% |
| HRM large | 1.0 h | 14,232 | 75.5% | 21.8% | 0.0% |
| HRM large | 1.5 h | 21,480 | 82.9% | 38.0% | 0.5% |
| HRM large | 2.0 h | 28,726 | 83.8% | 37.7% | 0.8% |
| HRM large | 2.5 h | 35,966 | 86.0% | 43.2% | 0.8% |
| HRM large | 3.0 h | 43,202 | 85.4% | 39.8% | 1.5% |
| HRM large | 3.5 h | 50,438 | 88.6% | 52.2% | 3.5% |
| HRM large | 4.0 h | 57,656 | 85.2% | 57.2% | 6.8% |
| HRM large | 4.5 h | 64,876 | 88.2% | 59.2% | 11.8% |
| HRM large **final (averaged weights)** | 5.0 h | 72,094 | 89.1% | 68.2% | 21.6% |
| HRM medium | 0.5 h | 19,354 | 85.4% | 53.3% | 2.2% |
| HRM medium | 1.0 h | 39,034 | 80.1% | 49.8% | 3.0% |
| HRM medium | 1.5 h | 58,714 | 87.8% | 61.8% | 7.5% |
| HRM medium | 2.0 h | 78,362 | 89.5% | 57.8% | 6.2% |
| HRM medium | 2.5 h | 97,980 | 89.0% | 64.5% | 11.2% |
| HRM medium | 3.0 h | 117,580 | 86.0% | 62.0% | 10.2% |
| HRM medium | 3.5 h | 137,176 | 90.5% | 66.7% | 15.5% |
| HRM medium | 4.0 h | 156,722 | 89.2% | 63.3% | 10.5% |
| HRM medium | 4.5 h | 176,230 | 89.4% | 62.0% | 13.5% |
| HRM medium **final (averaged weights)** | 5.0 h | 195,750 | 88.4% | 71.4% | 25.2% |

**First RTX 4090 continuation, stage 07 (starts from the 5-hour finals above):**

| Model | Training time | Updates | Beginner 9×9 (live) | Intermediate 16×16 (average) | Intermediate 15×13 (average) | Expert (average) |
|---|---|---|---|---|---|---|
| HRM large | 5.5 h | 116,326 | 85.8% | 63.8% | 31.5% | 10.9% |
| HRM large | 6.0 h | 160,698 | 87.5% | 66.8% | 28.5% | 9.1% |
| HRM large | 6.5 h | 205,060 | 83.0% | 69.7% | 36.7% | 15.8% |
| HRM large | 7.0 h | 249,378 | 86.5% | 72.9% | 36.3% | 20.8% |
| HRM large **final (slow average), from the plot** | 7.3 h | 273,582 | 90.9% | 72.5% | – | 29.3% |
| HRM medium | 5.5 h | 318,576 | 87.8% | 71.0% | 44.3% | 32.1% |
| HRM medium | 6.0 h | 441,612 | 91.0% | 71.8% | 38.6% | 26.8% |
| HRM medium | 6.5 h | 565,200 | 88.8% | 71.1% | 41.8% | 29.3% |
| HRM medium | 7.0 h | 688,842 | 87.0% | 73.0% | 39.8% | 29.7% |
| HRM medium **final (average), from the plot** | 7.3 h | 776,004 | 90.4% | 77.0% | – | 33.7% |

How to read this table:
- **Weights per column:** the beginner column uses the live weights; the other columns use the 0.9995 average. The
  live weights scored much lower on expert at this stage, e.g. 3.5% (large) and 22.5% (medium) at 7.0 h.
- **Hours:** 0-5 h are T4 hours and 5-7.3 h are RTX 4090 hours. The 4090 made about 6× more updates per hour, so
  compare by updates, not hours.
- **Full evaluations:** the "final" rows come from the end-of-run plot. The full evaluations are in section 4.2;
  medium's are 89.9% / 76.8% / 45.1% / 31.5%.

**Second RTX 4090 continuation, stage 08 (starts from the 7.3-hour models; every 5th curve point, plus the last):**

| Model | Training time | Updates | Beginner 9×9 (live) | Intermediate 16×16 (average) | Intermediate 15×13 (average) | Expert (average) |
|---|---|---|---|---|---|---|
| HRM large | 7.8 h | 317,866 | 87.0% | 69.6% | 40.9% | 24.4% |
| HRM large | 10.3 h | 539,710 | 85.0% | 68.9% | 34.6% | 20.5% |
| HRM large | 12.8 h | 761,450 | 86.3% | 69.7% | 36.2% | 16.4% |
| HRM large | 15.3 h | 983,230 | 84.8% | 67.7% | 35.9% | 11.2% |
| HRM large (cool-down begins) | 17.8 h | 1,204,978 | 86.8% | 68.2% | 36.2% | 15.1% |
| HRM large | 18.8 h | 1,293,666 | 91.0% | 71.6% | 42.4% | 24.6% |
| HRM large **final (slow average)** | 19.2 h | 1,327,898 | 89.2% | 75.0% | 44.9% | 30.1% |
| HRM medium | 7.9 h | 899,572 | 87.3% | 77.2% | 45.0% | 30.0% |
| HRM medium | 10.4 h | 1,518,786 | 88.2% | 73.4% | 44.0% | 34.0% |
| HRM medium | 12.9 h | 2,138,260 | 87.7% | 69.8% | 40.5% | 24.6% |
| HRM medium | 15.4 h | 2,757,784 | 88.7% | 73.7% | 44.1% | 29.8% |
| HRM medium (cool-down begins) | 17.9 h | 3,376,950 | 89.5% | 74.4% | 41.4% | 32.0% |
| HRM medium | 19.4 h | 3,748,576 | 88.5% | 76.6% | 46.5% | 35.8% |

**What the stage-08 curves show**
- **Large:** its averaged weights got worse on expert during the long constant-learning-rate phase, falling from
  about 24% to 11-16%. They recovered only in the final cool-down.
- **Medium:** it moved between about 25% and 36% on expert with no clear trend.
- **Kept weights:** the "final" row for large is the full evaluation (1,500-3,000 games per board). Medium's run kept
  its 7.3-hour starting weights, so it has no final row here.
- **Sample sizes:** the curve points use 1,000 games per board (±3 points); the live-weight beginner column uses 400.

Charts: [`results/02_kaggle_30min_hrm_vs_trm/curves.png`](results/02_kaggle_30min_hrm_vs_trm/curves.png),
[`results/03_kaggle_5h_hrm_large_vs_medium/curves.png`](results/03_kaggle_5h_hrm_large_vs_medium/curves.png),
[`results/07_4090_continue/curves_through_7.3h.png`](results/07_4090_continue/curves_through_7.3h.png). Stage 08 has
no chart; its full curve is in [`results/08_4090_continue_19h/curve.csv`](results/08_4090_continue_19h/curve.csv).

### 4.6 Play-time variants (5-hour models)

| run | board | segments 2, thr 0.002 (default) | segments 4, thr 0.002 | segments 2, thr 0.0005 | segments 4, thr 0.0005 |
|---|---|---|---|---|---|
| hrm_large | Intermediate 16x16/40 | 68.2% (n=4000) | 66.9% (n=1000) | 69.4% (n=1000) | 70.6% (n=1000) |
| hrm_large | Intermediate 15x13/40 | 36.2% (n=4000) | 35.1% (n=1000) | 37.6% (n=1000) | 34.3% (n=1000) |
| hrm_large | Expert 30x16/99 | 21.6% (n=3000) | 19.8% (n=832) | 22.6% (n=1000) | 18.0% (n=832) |
| hrm_medium | Intermediate 16x16/40 | 71.4% (n=4000) | 70.4% (n=1000) | 68.8% (n=1000) | 71.4% (n=1000) |
| hrm_medium | Intermediate 15x13/40 | 40.8% (n=4000) | 41.4% (n=1000) | 39.3% (n=1000) | 38.7% (n=1000) |
| hrm_medium | Expert 30x16/99 | 25.2% (n=3000) | 23.1% (n=1000) | 24.8% (n=1000) | 25.5% (n=1000) |

None of the variants beats the default by more than the noise (±2-3 points at n = 1,000).

## 5. Speed

### 5.1 Training throughput

| Model | Params | Updates | Updates per hour | GPU |
|---|---|---|---|---|
| HRM 22.6M (30 min) | 22.6M | 6,954 | 13,908 | Tesla T4 (Kaggle) |
| TRM 21.2M (30 min) | 21.2M | 2,762 | 5,524 | Tesla T4 (Kaggle) |
| HRM large (5 h) | 22.6M | 72,094 | 14,419 | Tesla T4 (Kaggle) |
| HRM medium (5 h) | 5.7M | 195,750 | 39,150 | Tesla T4 (Kaggle) |
| HRM large, stage 07 (2.3 h) | 22.6M | 201,488 | 88,644 | RTX 4090 |
| HRM medium, stage 07 (2.4 h) | 5.7M | 580,254 | 246,619 | RTX 4090 |
| HRM large, stage 08 (11.9 h) | 22.6M | 1,054,316 | 88,701 | RTX 4090 |
| HRM medium, stage 08 (12.2 h) | 5.7M | 3,016,738 | 247,712 | RTX 4090 |

The RTX 4090 made 6.1× (large) and 6.3× (medium) as many updates per hour as the T4.

### 5.2 Classical solvers (original 2001 Java code, unmodified, Java 26, 1 CPU core)

| Solver | Board | Win rate (2,000 games) | Mean ms / game | Max ms / game | Probes / game | Games / s (1 core) |
|---|---|---|---|---|---|---|
| CSP | 8×8/10 | 81.2% | 0.059 | 1.6 | 48 | 16,881 |
| CSP | 9×9/10 | 91.5% | 0.048 | 1.4 | 66 | 20,923 |
| CSP | 16×16/40 | 76.3% | 0.126 | 1.4 | 182 | 7,955 |
| CSP | 15×13/40 | 45.1% | 0.178 | 3.5 | 99 | 5,625 |
| CSP | 30×16/99 | 34.4% | 0.343 | 26.0 | 233 | 2,913 |
| Equation | 8×8/10 | 71.7% | 0.323 | 5.3 | 46 | 3,093 |
| Equation | 9×9/10 | 82.0% | 0.359 | 4.2 | 63 | 2,787 |
| Equation | 16×16/40 | 64.0% | 1.339 | 5.5 | 161 | 747 |
| Equation | 15×13/40 | 37.0% | 0.849 | 6.7 | 94 | 1,178 |
| Equation | 30×16/99 | 26.5% | 3.221 | 10.1 | 205 | 310 |
| SinglePoint | 8×8/10 | 40.2% | 0.041 | 1.4 | 39 | 24,205 |
| SinglePoint | 9×9/10 | 66.1% | 0.066 | 1.1 | 61 | 15,261 |
| SinglePoint | 16×16/40 | 30.9% | 0.215 | 1.7 | 155 | 4,640 |
| SinglePoint | 15×13/40 | 3.1% | 0.068 | 1.5 | 49 | 14,800 |
| SinglePoint | 30×16/99 | 0.5% | 0.126 | 2.0 | 90 | 7,970 |

### 5.3 Neural agents playing on a T4 GPU, many games in parallel (games per second)

| Model (Tesla T4, batched) | 8×8/10 | 9×9/10 | 16×16/40 | 15×13/40 | 30×16/99 |
|---|---|---|---|---|---|
| HRM 22.6M (30 min) | 118.1 | 110.7 | 17.3 | 21.0 | 7.6 |
| TRM 21.2M (30 min) | 34.9 | 30.1 | 4.6 | 6.6 | 2.1 |
| HRM large (5 h) | 125.0 | 128.5 | 19.4 | 19.9 | 5.5 |
| HRM medium (5 h) | 375.0 | 363.6 | 57.9 | 53.0 | 15.8 |

Better models play longer games before hitting a mine, so these numbers mix model speed with skill.

### 5.4 Neural agents on a CPU, one board at a time (rough)

| Model | Multiply-adds per expert move | Time per expert move | Approx. time per expert game |
|---|---|---|---|
| HRM tiny 41.6K | 0.11 billion | 9.5 ms | 0.3 s |
| HRM medium 5.7M | 15.4 billion | 154 ms | about 4.4 s (28.6 moves per game) |
| HRM large 22.6M | 61.3 billion | 508 ms | about 15 s |
| TRM 21.2M | 150.4 billion | 3.5 s | – |

Raw timings are in [`results/06_speed/`](results/06_speed/). They come from only 2-3 repeats; two entries (large on
16×16, TRM on 9×9) were clear outliers and aren't used.

**Bottom line on speed:** on the same CPU, CSP is about 13,000× faster than HRM medium per expert game, and still
about 180× faster than HRM medium running on a T4.

The 7.3-hour and 19-hour models use the same architectures as the 5-hour ones, so the per-move costs above apply to
them too. They weren't timed separately.

## 6. Discussion

- **Why HRM beat TRM here:** we had unlimited training data, so overfitting (where TRM's smaller design helps) wasn't
  the bottleneck. Training time was, and each TRM update cost 2.5× more.
- **Why size didn't pay off in 5 hours:** Minesweeper is a fixed calculation, not a knowledge problem, so a small
  network can represent the rules. What matters is getting enough training steps to drive errors very low, because an
  expert game needs hundreds of correct "safe" calls in a row.
  - The continuations fit this picture: whichever model had more updates at a given time was ahead.
  - Large needed 1.33 million updates, about 1.7× medium's 0.78 million, to end up level with it. The two runs'
    learning-rate schedules differ, so this per-update comparison is rough.
  - Beyond that point, more updates bought little for either size. Medium gained nothing from another 3 million;
    large gained only in its final cool-down.
- **Why weight averaging helped so much:** expert play depends on tiny error rates per cell, and the averaged
  weights are smoother than the live ones.
- **Ceiling:** some expert games require pure guesses, so no solver can win them all. Strong solvers are commonly
  reported at roughly 40% on expert under similar rules (not verified here), so the realistic target is matching CSP
  rather than beating it by much.
  - Our best HRM matches CSP on intermediate, but sits about 3 points below it on expert (31.5% vs 34.4%).
  - Its expert win rate stopped improving at about 30-32%.
  - Closing that gap probably needs a change of method rather than more of the same training. Two candidates are
    multi-step Q-learning, and CSP for certain deductions combined with the HRM for guesses.
- **3D Minesweeper (prediction, not tested):**
  - An exact CSP solver's cost grows exponentially with how tangled the frontier is. In 3D the frontier becomes a
    surface rather than a line, so that cost should blow up quickly.
  - A neural network's cost grows only in proportion to the number of cells.
  - So in 3D, ML is likely to become faster than *exact* CSP beyond small cubes, though probably not faster than
    approximate classical solvers.

## 7. Open threads

- **The expert gap to CSP.** The best HRM is about 3 points short (31.5% vs 34.4%), and more training of the same
  kind has stopped helping (section 4.2). Two things to try:
  - a larger evaluation of the best model against CSP on identical boards, to measure the gap precisely;
  - a hybrid: CSP for certain deductions, the HRM only for guesses.
- **Does training on the agent's own games help?** Medium's continuations used it and large's didn't. Separating that
  effect from model size needs a matched pair of runs.
- **Longer Kaggle continuation: prepared, never run**
  ([`code/notebooks/3_kaggle_hrm_continue_2_sessions.ipynb`](code/notebooks/3_kaggle_hrm_continue_2_sessions.ipynb)).
  - What it does: continues the 5-hour large and medium models for two Kaggle sessions of about 9.6 hours each.
  - Each session ends with a cool-down in the learning rate and a full evaluation, and resumes automatically if it's
    cut off. Instructions are inside the notebook.
  - Starting point: as written, it starts from the 5-hour models. The two RTX 4090 runs (section 4.2) were done
    instead of it and went further, so this notebook is now superseded.
- **Ideas not yet tried:**
  - a fair long TRM run,
  - a scaling run on one schedule (small, medium and large),
  - a 3D Minesweeper test of exact CSP vs a 3D HRM.

## 8. How to reproduce

```bash
# train (any GPU or CPU); see --help for all options
python code/minesweeper_rm.py train --arch hrm --name hrm_medium --d 192 --blocks 4 --lr 6e-4 --minutes 300 --out out
# continue from a checkpoint for N more updates, resuming automatically if interrupted
python code/minesweeper_rm.py train --arch hrm --name hrm_medium --init checkpoints/hrm_medium_5.7M_kaggle_5h.pt --updates 300000 --resume --out out
# evaluate any checkpoint on any board (WIDTHxHEIGHTxMINES); it plays with the weights the checkpoint names
python code/minesweeper_rm.py eval --ckpt checkpoints/hrm_medium_onpolicy_5.7M_4090_7.3h.pt --boards 8x8x10,16x16x40,30x16x99 --games 1000
# print a checkpoint's settings and learning curve (no torch needed)
python code/tools/ckpt_info.py checkpoints/hrm_large_22.6M_4090_7.3h.pt
# classical solvers: extract third_party/PGMS-CSPStrategy.tar.gz into the archive root, then from the archive root:
javac -cp PGMS-CSPStrategy/pgms.jar -d bench code/classical_benchmark/map/Bench.java
java -cp "bench;PGMS-CSPStrategy/pgms.jar" map.Bench csp.CSPStrategy 30 16 99 2000 300   # ':' instead of ';' on Linux/macOS
```

Kaggle: import a notebook from `code/notebooks/`, set **Accelerator → GPU T4 x2**, then **Save Version → Save & Run
All (Commit)**. Each notebook's first cell has step-by-step instructions.

**The RTX 4090 continuations can't be reproduced exactly.** The script version that ran them wasn't archived. It had
features the current script lacks: a second, slower weight average; validation-loss tracking with rollback; a timed
cool-down; and weight selection among five candidates. The closest the current script gets, for medium, is:
`train --arch hrm --name hrm_medium --init checkpoints/hrm_medium_5.7M_kaggle_5h.pt --lr 2e-4 --ema 0.9995 --p_agent 0.3 ...`.
For large, use `--lr 1e-4` and `--p_agent 0`.

## 9. Files

- **`code/`**
  - `minesweeper_rm.py`: the main script. Environment, the HRM core, training (including resume), evaluation, and the
    command line for both agents.
  - `trm.py`: the TRM core. `models_common.py`: the building blocks HRM and TRM share. All three files must stay in
    the same folder.
  - `notebooks/`: the three Kaggle notebooks: 30-minute HRM vs TRM; 5-hour large vs medium; a two-session
    continuation that was prepared but never run.
  - `tools/`: the scripts that build those notebooks, local test harnesses that simulate the Kaggle runs, the
    speed benchmarks, and `ckpt_info.py`, which prints a checkpoint's settings and learning curve without torch.
  - `classical_benchmark/`: the Java timing harness for the 2001 solvers.
- **`prototype/`:** the first CPU experiment, self-contained: `hrm_minesweeper_cpu_prototype.py`, its checkpoint
  `hrm_tiny_41k_cpu_3.5min.pt`, and `results/` (training log, win rates). Rerunning the script writes
  new outputs next to it (`hrm_agent.pt`, `train_log.txt`, `results.json`) without touching `results/`.
- **`results/`** (stage 01 is `prototype/results/`)
  - `02`: Kaggle 30-minute run (logs, results, charts; includes the exact script version that ran).
  - `03`: Kaggle 5-hour run.
  - `04`: extra boards played on CPU.
  - `05`: classical solver rerun.
  - `06`: speed measurements.
  - `07`: first RTX 4090 continuation (5 h → 7.3 h).
    - Its end-of-run plot (`curves_through_7.3h.png`).
    - The settings and learning curves taken from the two checkpoints (`ckpt_info_*.json`, `curve.csv`).
    - A README listing what wasn't kept.
  - `08`: second RTX 4090 continuation (7.3 h → about 19 h).
    - The raw results (`results_hrm_*.json`): final evaluation, curve, validation history, weight selection,
      training log.
    - CSVs derived from them (`summary.csv`, `weight_selection.csv`, `curve.csv`) and a README.
- **`checkpoints/`:** six models, archive only. Load one with `minesweeper_rm.py eval --ckpt ...`.
  - Four from Kaggle: `*_kaggle_30min.pt`, `*_kaggle_5h.pt`.
  - Two from the first RTX 4090 continuation: `hrm_large_22.6M_4090_7.3h.pt`, and
    `hrm_medium_onpolicy_5.7M_4090_7.3h.pt`, which is the **best model**: stage 08 kept these weights.
  - Not archived: the 19.2-hour HRM large from stage 08.
  The prototype checkpoint (in `prototype/`) is a plain state dict for `hrm_minesweeper_cpu_prototype.HRM()`. Importing that
  script has no side effects; `code/tools/bench_speed.py` shows how to load it.
- **`figures/`:** background charts of published win rates, classical vs ML solvers (from the proposal).
- **`requirements.txt`:** the Python packages the scripts need (torch, pandas, matplotlib).
- **`third_party/`:** the unmodified GPL code for the classical solvers, plus source links.

## 10. Caveats

- **Published comparison numbers come from other implementations.** "CSP (paper)" and "Bandit (paper)" are the
  published figures. Our reruns of the classical solvers use the same rules as our agents; the bandit agents were not
  rerun.
- **Small samples:** CPU-only evaluations (section 4.4) and CPU timings (section 5.4) use small samples or few repeats.
- **Gaps in the continuation runs (section 4.2).**
  - The code version that ran them wasn't archived.
  - The 19.2-hour large checkpoint wasn't kept.
  - The 7.3-hour large model was scored only on stage 08's 1,000-game selection set.
  - Their "training hours" mix two GPUs, so compare by updates instead.
- **Weight-selection scores run high.** Each run kept the best of several candidates scored on the same games, which
  inflates the winner's selection score. The report quotes independent final evaluations wherever they exist.
- **Simplified training:** our "agents" are trained to predict mines from the true board (γ = 0), not with the
  multi-step Q-learning (DQN) used in the HRM-Agent paper.
- **Single runs:** every model was trained once (one seed), so run-to-run variation isn't measured.
