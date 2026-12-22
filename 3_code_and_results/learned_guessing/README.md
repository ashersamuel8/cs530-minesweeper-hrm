# HRM + outcome head, and HRM + value head + one-step lookahead

Two setups built on the best model so far (HRM medium, 5.7M parameters). They change only what happens when no cell is
certainly safe and the player has to guess.

| Setup | How it guesses |
|---|---|
| **HRM + outcome head** | A small added network predicts which number each covered cell would show. The player picks a low-risk cell whose number is hard to predict, because that number reveals more. |
| **HRM + value head + one-step lookahead** | A small added network predicts the chance of winning from a position. For each promising cell, the player goes through every number that could appear, scores the board that would result, and picks the cell with the best average. |

The HRM's own weights never change. Only the small added networks ("heads") were trained.

## Results

Expert boards (30x16, 99 mines, safe first click). Every row is the same 4,000 boards.

| Setup | Win rate | Change from HRM alone (95% CI) |
|---|---|---|
| HRM alone | 35.4% | |
| HRM + outcome head | 35.9% | +0.6 (-1.2 to +2.3), no clear change |
| **HRM + value head + one-step lookahead** | **39.8%** | **+4.5 (+2.7 to +6.2)** |

`python make_table.py` recomputes this table from `results/results.json`.

### Read this before quoting the numbers

- **Both setups also use an exact solver.** It opens the provably safe cells and supplies exact mine probabilities. HRM alone
  does all of that itself, so the +4.5 points include whatever the solver adds.
- **There is no evidence that the HRM caused the gain.** The same lookahead, scored by a tiny network that never sees the HRM
  (`scalar_value.py`), also won 39.8% of these boards. Over the 8,960 boards both played, the HRM version was ahead by 0.2
  points (95% CI -0.8 to +1.2).
- **A simple rule without any learning did better.** Picking the cell with the best chance of surviving this click and the next
  one won 41.1% of these boards.
- **Compare win rates only within this table.** Earlier evaluations of the same HRM weights on other boards gave 31.5%, 33.7%
  and 36.0% (`../results/07_4090_continue`, `../results/08_4090_continue_19h`).
- Each head was trained once, for 4 minutes (outcome) and 14 minutes (value) on two T4 GPUs.

The `han` branch tests a different one-step lookahead: no value head, and only between equally risky cells. It uses another
HRM checkpoint and other boards, so its win rates are not comparable with these.

## Play with the trained heads

The trained heads are in `results/heads.pt`. The HRM checkpoint is not in git; put it at
`../checkpoints/hrm_medium_onpolicy_5.7M_4090_7.3h.pt` or pass `--ckpt`.

```
python play_trained.py --setup outcome   --games 100
python play_trained.py --setup value     --games 100
python play_trained.py --setup hrm_alone --games 100
```

These are the first test boards of the Kaggle run, so the script also says how many games end the same way as they did there.
On a laptop CPU, a fresh copy of this folder matched the Kaggle run on 60 of 60 boards (outcome), 12 of 12 (value) and 39 of
40 (HRM alone). Expect roughly 2, 45 and 10 seconds per game there, so use fewer games for `value`. A GPU is much faster.

## Train and test again (about 75 minutes on Kaggle, T4 x2)

1. Make the data on a CPU (about half an hour on a laptop):
   ```
   python make_data.py train --games 8000 --start 0         (repeat with --start 8000, 16000, 24000)
   python make_data.py exact --games 4000 --start 0         (repeat with --start 4000, 8000, 12000)
   python scalar_value.py fit
   python scalar_value.py play --games 4000 --start 0       (repeat with --start 4000, 8000, 12000)
   ```
2. Run `python build_notebook.py`. It writes the notebook and `kaggle_upload/learned_guessing_data.zip`, which holds the data
   and the HRM checkpoint.
3. Follow the steps at the top of `learned_guessing_kaggle.ipynb`.

## How it works

- **Same start for both.** An exact solver opens every provably safe cell. A head is used only when none is left.
- **Outcome head.** Picks the cell with the highest log P(safe) + lambda x entropy of the predicted number. P(safe) comes from the
  solver and the number prediction from the head. Lambda (0.01) was chosen on separate validation boards.
- **Value head.** Picks the cell with the highest sum over n of P(safe and shows n) x V(board after seeing n). The probabilities
  come from the solver and V from the head. There was nothing to tune.
- **What the heads see.** The HRM's final high-level state for the board, plus the solver's mine probabilities. The value head
  also sees ten summary numbers, such as how many mines are left.
- **What V learned.** The chance of winning if a player that always takes the lowest-risk cell finishes the game. It was trained on
  406,751 positions from 31,075 games, labelled with how each game really ended. The hidden mines only answer clicks; they never
  decide which cell is clicked.
- **Candidates.** The 8 lowest-risk cells. Cells far from any number all have the same risk, so at most four stand in for them.
- **Separate boards.** Training, validation and test boards use different seeds. The script checks that no HRM weight changed.
- **Time limits.** Boards are played in a fixed order and a started block is always finished, so how many boards count does not
  depend on the results.

## Files

| File | Purpose |
|---|---|
| `learned_guessing.py` | trains both heads and plays both setups; this is the code that ran on Kaggle |
| `play_trained.py` | plays with the trained heads, no training |
| `learned_guessing_kaggle.ipynb` | the notebook that ran, with the code embedded |
| `exact_fast.py` | the exact solver both setups use |
| `make_data.py` | training positions, and the solver-only comparison players |
| `scalar_value.py` | the comparison player that uses the same lookahead without the HRM |
| `build_notebook.py` | builds the notebook and its data upload |
| `test_exact_fast.py` | checks the solver against brute force |
| `make_table.py` | rebuilds the results table above |
| `results/results.json` | everything from the Kaggle run, including the result of every board |
| `results/hrm_setups.csv` | the results table above |
| `results/heads.pt` | the trained outcome and value heads |
| `results/summary.csv`, `results/learned_guessing.png` | the notebook's own table and figure. Each player there has a different number of boards, and changes are measured against the solver that always takes the lowest-risk cell, not against HRM alone. |
