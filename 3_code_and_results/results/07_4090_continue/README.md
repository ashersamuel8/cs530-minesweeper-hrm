# 07: continuation of the 5-hour models on an RTX 4090

Both 5-hour Kaggle models (stage 03) were trained further on one NVIDIA RTX 4090, for about 2.3 more hours each
(7.3 training hours in total, counting the 5 Kaggle hours). This run was **not** the Kaggle notebook
`code/notebooks/3_kaggle_hrm_continue_2_sessions.ipynb`. That notebook was prepared but never run.

| | hrm_large | hrm_medium_onpolicy |
|---|---|---|
| Started from | `checkpoints/hrm_large_22.6M_kaggle_5h.pt` | `checkpoints/hrm_medium_5.7M_kaggle_5h.pt` |
| Result | `checkpoints/hrm_large_22.6M_4090_7.3h.pt` | `checkpoints/hrm_medium_onpolicy_5.7M_4090_7.3h.pt` |
| Extra training | 136.4 min, 201,488 updates | 141.2 min, 580,254 updates |
| Total updates | 273,582 | 776,004 |
| Peak learning rate | 1e-4 | 2e-4 |
| Weight averages kept | EMA 0.9995 and a slower one, 0.9999 | the same |
| Weights picked for play | slow average (0.9999) | EMA 0.9995 |
| Games driven by the agent | 0% | 30% (`p_agent 0.3`) |

## What is here and where it came from

- **`ckpt_info_*.json`:** everything except the weights that is stored in each checkpoint (settings, metadata,
  learning curve). Extracted with `code/tools/ckpt_info.py`.
- **`curve.csv`:** both runs' learning curves from those files.
  - Phase 1 is the Kaggle T4 run; phase 2 is the 4090 continuation.
  - "live" columns use the live weights. "ema" columns use the 0.9995 average, recorded only in phase 2.
  - The phase-2 "ema" columns are what the plot shows for 16×16 and expert.
- **`curves_through_7.3h.png`:** the plot made at the end of the run. Its last points are the final evaluation:

  | Board | hrm_large (7.3 h) | hrm_medium_onpolicy (7.3 h) |
  |---|---|---|
  | Beginner 9×9/10 | 90.9% | 90.4% |
  | Intermediate 16×16/40 | 72.5% | 77.0% |
  | Expert 30×16/99 | 29.3% | 33.7% |

## What is missing

- **The final evaluation's raw output.** The results JSON, summary.csv, logs and per-board game counts were not kept.
  The final numbers above come from the plot only, so they have no confidence intervals.
  - **Stage 08 fills this gap.**
    - Medium: the stage-08 run kept the 7.3-hour medium weights, so its final evaluation is a full evaluation of
      this model (all 8 boards, 1,000-3,000 games each). It gives 79.9% / 89.9% / 76.8% / 45.1% / 31.5% on the
      standard boards; the plotted numbers above lie inside its confidence intervals.
    - Large: the 7.3-hour weights were scored on 1,000 games per board while choosing which weights to keep
      (`weight_selection.csv`, candidate `init`).
  - See `../08_4090_continue_19h/`.
- **The script version that ran.** It had a second, slower weight average (`ema_slow`) that the current
  `code/minesweeper_rm.py` doesn't have. The current script can still load and evaluate both checkpoints.
- **Comparable hours.** The plot's "training hours" axis mixes T4 hours (0-5 h) and 4090 hours (5-7.3 h). The 4090
  made about 6× as many updates per hour, so the per-update panels are the fair comparison.
