# Further training of HRM-Medium with different recipes (Q3)

Every run starts from HRM-Medium (`hrm_medium_onpolicy_5.7M_4090_7.3h.pt`). `control` changes nothing.

| Recipe | Settings that differ from the control |
|---|---|
| `deep` | gradients through the whole last cycle, 0 to 2 extra passes without gradients |
| `recover` | keeps playing after mistakes (extra loss weight 4); the model plays 70% of games, not 30% |
| `rules` | penalty for breaking clue rules, weight 0.1, ramp setting 2,000 |
| `dream` | imagined boards (weight 0.5) and a win predictor |

No recipe reliably beat the control, after 30 minutes (`30_minutes/`, all four) or longer training (`3_hours/`).
There, `control` and `deep` trained for 3 hours (313,270 and 256,742 updates). `recover` and `rules` made 310,000 updates
on Sachan's RTX A6000 (3.2 and 3.6 hours).

| Longer runs | Expert win rate |
|---|---:|
| `control` | 33.3% |
| `deep` | 34.1% |
| `recover` | 32.8% |
| `rules` | 28.9% (not significant after correction) |

`results_*.json` has all settings under `meta`. Model files are not included.
