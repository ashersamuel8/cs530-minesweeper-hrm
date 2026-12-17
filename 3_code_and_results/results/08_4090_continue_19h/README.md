# 08: second continuation on the RTX 4090 (7.3 h → about 19 h)

Both 7.3-hour models (stage 07) were trained for about 12 more hours each on the same RTX 4090. As in stage 07, the
script version that ran isn't archived. It also added validation-loss tracking, rollback on loss spikes (none
happened), and a cool-down over the last 15% of the time budget.

| | hrm_large | hrm_medium |
|---|---|---|
| Started from | 7.3-hour model, 273,582 updates (`checkpoints/hrm_large_22.6M_4090_7.3h.pt`) | 7.3-hour model, 776,004 updates (`checkpoints/hrm_medium_onpolicy_5.7M_4090_7.3h.pt`) |
| Extra training | 713 min, 1,054,316 updates | 731 min, 3,016,738 updates |
| Total | 19.2 training hours, 1,327,898 updates | 19.5 training hours, 3,792,742 updates |
| Learning rate | 1e-4, then cool-down | 6.86e-5, then cool-down |
| Games driven by the agent | 0% | 30% |
| Stopped because | time limit | time limit |
| **Weights kept after training** | **slow average (0.9999) of the 19.2-hour run** | **the starting weights (`init`), i.e. the 7.3-hour model** |

## Final evaluation (the weights kept)

| Board | hrm_large: 19.2 h | hrm_medium: = the 7.3-h model | games |
|---|---|---|---|
| Beginner 8×8/10 | 79.0% (77.5-80.4) | 79.9% (78.5-81.3) | 3,000 |
| Beginner 9×9/10 | 89.2% (88.0-90.2) | 89.9% (88.7-90.9) | 3,000 |
| Intermediate 16×16/40 | 75.0% (73.1-76.9) | 76.8% (75.0-78.6) | 2,000 |
| Intermediate 15×13/40 | 44.9% (42.7-47.0) | 45.1% (43.0-47.3) | 2,000 |
| Expert 30×16/99 | 30.1% (27.8-32.4) | 31.5% (29.2-33.9) | 1,500 |
| Dense 16×16/50 (never trained on) | 50.5% (47.4-53.6) | 52.3% (49.2-55.4) | 1,000 |
| Expert-lite 30×16/80 (never trained on) | 61.2% (58.1-64.2) | 61.0% (57.9-64.0) | 1,000 |
| Large 24×24/90 (never trained on) | 68.9% (66.0-71.7) | 68.3% (65.4-71.1) | 1,000 |

The brackets are 95% intervals.

**These results agree with stage 07's plot.** The plotted final numbers for the 7.3-hour medium model (90.4% / 77.0% /
33.7%) all lie inside the intervals above.

## How the kept weights were chosen

After training, the script played five candidates on one fixed set of 1,000 games per board and kept the one with
the highest mean win rate. The candidates were:
- `ema`: the 0.9995 average;
- `ema_slow`: the 0.9999 average;
- `best`: the lowest-validation-loss snapshot;
- `raw`: the live weights;
- `init`: the starting weights.

All scores are in `weight_selection.csv`.
- **Large:** `ema_slow` won with a 50.7% mean, against 47.3% for the starting weights. So 12 more hours helped large.
- **Medium:** `init` won with 52.6%, against 52.4% (`best`) and 51.2% (`ema`). That's a tie within noise, so 3 million
  more updates gave no measurable gain.
- **The winner's selection score runs high.** The best of five on the same games is biased upward. For example,
  medium `init` scored 36.0% on expert in selection but 31.5% in the independent final evaluation. Use the final
  evaluation numbers.

## Files

- **`results_hrm_large.json`, `results_hrm_medium.json`:** the raw output of this run, with these sections:
  - `meta`: settings;
  - `final`: final evaluation;
  - `curve`: learning curve since the start of the 5-hour run;
  - `stop`: validation history and weight selection;
  - `train_log`.

  The first 13 curve points of each file are identical to the curves stored in the stage-07 checkpoints.
- **`summary.csv`:** the final evaluation above.
- **`weight_selection.csv`:** every candidate's selection scores.
- **`curve.csv`:** the learning curve from both files, labelled by stage.
  - "live" columns use the live weights. "ema" columns use the 0.9995 average on the same fixed 1,000 games per
    board.
  - In this stage those "ema" columns cover all five standard boards.

## Not kept

- **The 19.2-hour hrm_large checkpoint (`.pt`).** It isn't in the project. The medium model kept by this stage is
  already archived (`checkpoints/hrm_medium_onpolicy_5.7M_4090_7.3h.pt`).
- **Logs and plot.** There's no plot or stdout log, but `train_log` inside each JSON has the loss every 1,000 updates.
