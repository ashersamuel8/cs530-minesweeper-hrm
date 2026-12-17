# HRM and TRM agents for Minesweeper: project report

Archive of everything produced in this project (October-November 2026): code, Kaggle notebooks, every result file and
log, a rerun of the classical solvers, speed benchmarks, and the trained models.

## Headline findings

1. **Best neural agent: HRM medium (5.7M parameters, 5 hours on one Kaggle T4).** Win rates: beginner 8×8
   76.6%, beginner 9×9 88.4%, intermediate 16×16
   71.4%, intermediate 15×13 40.8%,
   expert 25.2%.
2. **The classical CSP solver (Studholme, 2001) still wins on every board.** We reran it under the same rules as our
   agents: 81.2% / 91.5% / 76.3% / 45.1% / 34.4%. That confirms the numbers from the paper (~80 / ~44 / ~34%).
3. **The CSP solver is also thousands of times faster.** It plays an expert game in 0.34 ms on
   one CPU core. HRM medium needs about 4.4 s per expert game on the same CPU, or about 63 ms per game when many
   games run in parallel on a T4 GPU.
4. **The neural agents clearly beat the bandit approach.** Its best agents scored 77.0% / 57.9% / 4.1% (beginner /
   intermediate / expert). HRM medium is roughly level on beginner and well ahead on intermediate and expert.
5. **HRM beat TRM at equal size and equal training time.** Each TRM update cost about 2.5× more. Per update both
   learned at about the same rate, so TRM needed 2-2.5× longer to reach the same accuracy.
6. **For a fixed GPU budget, the smaller model won.** After 5 hours, the 5.7M model beat the 22.6M model on
   intermediate and expert, because it made 2.7× more updates. Per update, the large model learned at least as fast,
   and it was still improving steeply at the end, so it may overtake with much longer training.
7. **Averaging the weights helped a lot; extra thinking at play time didn't.** Keeping a running average of the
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

## 3. The agents ([`code/minesweeper_rm.py`](code/minesweeper_rm.py))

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
- **How it plays:** open every cell with a predicted mine chance under 0.2%. If there are none, open the single safest cell.
- **Training data:**
  - games on five board sizes, driven by a helper that clicks random safe cells (85% of clicks on the edge of the
    revealed area);
  - cells on that edge count 4× in the loss;
  - an option to let the agent drive its own games exists, but trained worse in short tests.

**How HRM and TRM differ**
- **HRM:** separate high-level (H) and low-level (L) modules. Each pass runs 2 cycles of (2 L-steps, then 1 H-step).
  Training uses HRM's shortcut, where only the final L and H steps get gradients.
- **TRM:** one shared network. Each pass runs 2 recursions; each recursion updates the hidden state 3 times, then the
  answer once. Training backpropagates through the whole last recursion.

**Sizes**
- 22.6M HRM: 384 channels, 4 blocks per module.
- 5.7M HRM: 192 channels.
- 21.2M TRM: one 2-block network, 736 channels.
- CPU prototype ([`code/hrm_minesweeper_cpu_prototype.py`](code/hrm_minesweeper_cpu_prototype.py)): a simpler 41.6K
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

### 4.2 Boards the models never trained on (Kaggle evaluation)

| Board (never trained on) | HRM 22.6M (30 min) | TRM 21.2M (30 min) | HRM large (5 h) | HRM medium (5 h) |
|---|---|---|---|---|
| Dense 16×16/50 | 21.5% | 7.0% | 40.9% | 43.9% |
| Expert-lite 30×16/80 | 34.3% | 12.5% | 53.3% | 55.6% |
| Large 24×24/90 | 44.1% | 18.2% | 58.1% | 61.1% |

### 4.3 Extra board sizes, played on CPU after the 30-minute run (small samples)

| Board | Mine density | HRM 22.6M (30 min) | TRM 21.2M (30 min) |
|---|---|---|---|
| 5×5/4 | 16% | 70.8% (n=400) | 67.2% (n=320) |
| 6×6/6 | 17% | 72.1% (n=333) | 60.4% (n=111) |
| 9×9/5 | 6% | 99.7% (n=294) | 98.0% (n=98) |
| 9×9/15 | 19% | 57.1% (n=98) | 40.8% (n=49) |
| 9×9/20 | 25% | 15.3% (n=98) | 2.0% (n=49) |
| 12×12/22 | 15% | 63.0% (n=54) | 55.6% (n=27) |

Mine density drives difficulty: on the same 9×9 board, win rate falls from about 99% to 15% as the mines go from 5 to 20.

### 4.4 Learning curves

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

Charts: [`results/02_kaggle_30min_hrm_vs_trm/curves.png`](results/02_kaggle_30min_hrm_vs_trm/curves.png),
[`results/03_kaggle_5h_hrm_large_vs_medium/curves.png`](results/03_kaggle_5h_hrm_large_vs_medium/curves.png).

### 4.5 Play-time variants (5-hour models)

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

### 5.1 Training throughput (Kaggle Tesla T4)

| Model | Params | Updates | Updates per hour | GPU |
|---|---|---|---|---|
| HRM 22.6M (30 min) | 22.6M | 6,954 | 13,908 | Tesla T4 |
| TRM 21.2M (30 min) | 21.2M | 2,762 | 5,524 | Tesla T4 |
| HRM large (5 h) | 22.6M | 72,094 | 14,419 | Tesla T4 |
| HRM medium (5 h) | 5.7M | 195,750 | 39,150 | Tesla T4 |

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

## 6. Discussion

- **Why HRM beat TRM here:** we had unlimited training data, so overfitting (where TRM's smaller design helps) wasn't
  the bottleneck. Training time was, and each TRM update cost 2.5× more.
- **Why size didn't pay off in 5 hours:** Minesweeper is a fixed calculation, not a knowledge problem, so a small
  network can represent the rules. What matters is getting enough training steps to drive errors very low, because an
  expert game needs hundreds of correct "safe" calls in a row.
- **Why weight averaging helped so much:** expert play depends on tiny error rates per cell, and the averaged
  weights are smoother than the live ones.
- **Ceiling:** some expert games require pure guesses, so no solver can win them all. Strong solvers are commonly
  reported at roughly 40% on expert under similar rules (not verified here), so the realistic target is matching CSP
  rather than beating it by much.
- **3D Minesweeper (prediction, not tested):**
  - An exact CSP solver's cost grows exponentially with how tangled the frontier is. In 3D the frontier becomes a
    surface rather than a line, so that cost should blow up quickly.
  - A neural network's cost grows only in proportion to the number of cells.
  - So in 3D, ML is likely to become faster than *exact* CSP beyond small cubes, though probably not faster than
    approximate classical solvers.

## 7. Open threads

- **Continuation run, prepared but not run yet** ([`code/notebooks/3_kaggle_hrm_continue_2_sessions.ipynb`](code/notebooks/3_kaggle_hrm_continue_2_sessions.ipynb)).
  It continues the 5-hour large and medium models for two Kaggle sessions of about 9.6 hours each. Each session ends
  with a cool-down in the learning rate and a full evaluation, and resumes automatically if a session is cut off.
  Instructions are inside the notebook.
- **Ideas not yet tried:**
  - a fair long TRM run,
  - a scaling run on one schedule (small, medium and large),
  - CSP for certain deductions combined with the HRM for guesses,
  - a 3D Minesweeper test of exact CSP vs a 3D HRM.

## 8. How to reproduce

```bash
# train (any GPU or CPU); see --help for all options
python code/minesweeper_rm.py train --arch hrm --name hrm_medium --d 192 --blocks 4 --lr 6e-4 --minutes 300 --out out
# continue from a checkpoint for N more updates, resuming automatically if interrupted
python code/minesweeper_rm.py train --arch hrm --name hrm_medium --init checkpoints/hrm_medium_5.7M_kaggle_5h.pt --updates 300000 --resume --out out
# evaluate any checkpoint on any board (WIDTHxHEIGHTxMINES)
python code/minesweeper_rm.py eval --ckpt checkpoints/hrm_medium_5.7M_kaggle_5h.pt --boards 8x8x10,16x16x40,30x16x99 --games 1000
# classical solvers: extract third_party/PGMS-CSPStrategy.tar.gz into the archive root, then from the archive root:
javac -cp PGMS-CSPStrategy/pgms-csp.jar -d bench code/classical_benchmark/map/Bench.java
java -cp "bench;PGMS-CSPStrategy/pgms-csp.jar" map.Bench csp.CSPStrategy 30 16 99 2000 300   # ':' instead of ';' on Linux/macOS
```

Kaggle: import a notebook from `code/notebooks/`, set **Accelerator → GPU T4 x2**, then **Save Version → Save & Run
All (Commit)**. Each notebook's first cell has step-by-step instructions.

## 9. Files

- **`code/`**
  - `minesweeper_rm.py`: the current script. Environment, HRM and TRM, training (including resume), evaluation.
  - `hrm_minesweeper_cpu_prototype.py`: the first CPU prototype.
  - `notebooks/`: the three Kaggle notebooks (30-minute HRM vs TRM; 5-hour large vs medium; two-session continuation).
  - `tools/`: the scripts that build those notebooks, local test harnesses that simulate the Kaggle runs, and the
    speed benchmarks.
  - `classical_benchmark/`: the Java timing harness for the 2001 solvers.
- **`results/`**
  - `01`: CPU prototype.
  - `02`: Kaggle 30-minute run (logs, results, charts; includes the exact script version that ran).
  - `03`: Kaggle 5-hour run.
  - `04`: extra boards played on CPU.
  - `05`: classical solver rerun.
  - `06`: speed measurements.
- **`checkpoints/`:** all five trained models, full archive only. Load one with `minesweeper_rm.py eval --ckpt ...`.
  The prototype checkpoint is a plain state dict for `hrm_minesweeper_cpu_prototype.HRM()`. That script reads
  command-line arguments when imported; `code/tools/bench_speed.py` shows how to load it.
- **`third_party/`:** the unmodified GPL code for the classical solvers, plus source links.

## 10. Caveats

- **Published comparison numbers come from other implementations.** "CSP (paper)" and "Bandit (paper)" are the
  published figures. Our reruns of the classical solvers use the same rules as our agents; the bandit agents were not
  rerun.
- **Small samples:** CPU-only evaluations (section 4.3) and CPU timings (section 5.4) use small samples or few repeats.
- **Simplified training:** our "agents" are trained to predict mines from the true board (γ = 0), not with the
  multi-step Q-learning (DQN) used in the HRM-Agent paper.
- **Single runs:** every model was trained once (one seed), so run-to-run variation isn't measured.

## 11. Random masked-board CSP development benchmark (November 20, 2026)

The historical results above are unchanged. A new baseline covers rectangular
and irregular connected boards; no neural model has yet been evaluated on this
new manifest.

- Generator and reproduction instructions: [`code/random_boards/README.md`](code/random_boards/README.md).
- Frozen development manifest: [`results/07_random_boards/development_v1/manifest.json`](results/07_random_boards/development_v1/manifest.json).
- Shape previews: [`preview.html`](results/07_random_boards/development_v1/preview.html).
- Smoke benchmark: [`csp_smoke/report.md`](results/07_random_boards/csp_smoke/report.md).
- Full benchmark: [`csp_full/report.md`](results/07_random_boards/csp_full/report.md).

The manifest contains 960 distinct masks and 24,000 saved mine placements,
balanced across 3 playable-cell-count groups, 4 density modes and 4 generation
methods. Bounding dimensions are 5–50, masks have at least 20 playable cells and
30% occupancy, and all masks are four-neighbor connected. Gameplay uses
eight-neighbor clues, automatic zero expansion and a fixed safe opening.

The original Studholme CSP is adapted to omit absent cells from constraints,
unknown counts and actions. The solver is otherwise retained. Tests verify
independent clue/flood behavior, reproducibility, manifest integrity and paired
rectangular agreement with the unmodified solver. All eight tests passed.

The smoke run completed 96 games without errors or timeouts. The full run won
9,307 of 24,000 games (38.78%), with 14,693 mine losses, zero errors, zero
timeouts and zero invalid-cell actions. The per-game wall-clock limit was
10 seconds. Mean measured wall time was 0.286 ms, p99 1.259 ms and maximum
444.136 ms; these include board construction/protocol overhead but exclude JVM
startup. Timing is specific to this local run.

| Actual mine-density mode | Games | CSP wins |
|---|---:|---:|
| Easy: 5%–<12% | 6,000 | 80.77% |
| Medium: 12%–<18% | 6,000 | 53.43% |
| Hard: 18%–<24% | 6,000 | 18.67% |
| Extreme: 24%–30% | 6,000 | 2.25% |

These are results for the explicitly sampled development distribution, not a
claim about all connected boards. Twenty-five placements share each mask;
game-level Wilson confidence intervals in the JSON reports are descriptive and
do not capture uncertainty over new shape distributions. A final held-out
configuration split remains to be defined before neural training.


## 12. Frozen generalization protocol and CSP baseline (November 20, 2026)

Implemented separate dynamic training, frozen validation (2,400 games), and 18 held-out test suites (24,000 games). The protocol reserves interior dimensions 17/23/31, extrapolated dimensions 41–50, interior densities 19–<21%, extrapolated densities 27–30%, and the carving generator. Irregular masks are excluded across splits under rotation/reflection; full rectangles have the documented geometry exception with placement exclusion.

All 14 tests and per-board acceptance passed; manifests are hash-sealed. CSP smoke tests passed before full baselines. Full validation: 1,093/2,400 wins (45.54%). Full test: 5,371/24,000 wins (22.38%). No errors, timeouts or invalid-cell actions. These overall rates reflect the new sampling protocol and are not directly comparable with the old development distribution.

See [baseline results](results/08_generalization_v1/BASELINE.md) and [implementation protocol](code/random_boards/PROTOCOL.md). The training sampler is implemented and validated but is not yet connected to the legacy rectangular neural trainer. Primary neural runs require fresh or compliant pretraining, because existing checkpoints saw the new held-out density band.


## 13. Masked HRM/TRM trainer and Rutgers Slurm preparation (November 20, 2026)

Added playable-mask support to observations, actions, zero expansion, frontier detection, latent states, residual convolutions and global summary pooling. Masked/padded cells are excluded from the supervised loss. Legacy rectangular calls remain supported.

The new `code/train_masked.py` connects the frozen training sampler to both architectures. Defaults are HRM 5,667,649 parameters and TRM 5,796,481 parameters, with validation-only EMA checkpoint selection. Checkpoints retain sampler, pool, recurrent state, optimizer, scaler and RNG states; interrupted/resumed CPU training was bit-identical in tests. Held-out evaluation requires a matching predeclared checkpoint/release/settings registration. No historical checkpoint initialization is accepted.

All 20 tests passed, including the prior generator/CSP protocol tests. Tiny HRM and TRM CPU smoke runs each completed eight updates with finite losses. See [local test evidence](results/09_masked_training_smoke/tests.log). These are correctness runs, not trained performance results.

Rutgers scripts in [code/slurm](code/slurm/README.md) prepare a GPU smoke test, a resumable 10,000-update pilot and full validation. They request one GPU and omit explicit CPU allocation flags, following the actual Rutgers account behavior. A transfer bundle is available under `dist/`. No remote training job was submitted, and CUDA execution/VRAM fit of the new trainer still requires the iLab smoke job. Sequential RL and search remain future work.
