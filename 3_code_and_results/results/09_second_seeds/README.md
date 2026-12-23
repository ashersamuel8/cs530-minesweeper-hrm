# Second training runs of five architectures

Same settings and number of updates as the six-hour runs, with random seed 1 instead of 0, on an iLab RTX 4500 Ada.

| Model | Expert, seed 0 | Expert, seed 1 |
|---|---:|---:|
| `hrm` | 22.2% | 18.1% |
| `hrm_fullgrad` | 27.1% | 26.5% |
| `trm_ms_ctl` | 26.7% | 28.2% |
| `prop` | 27.4% | 26.2% |
| `ff` | 21.2% | 22.4% |

1,500 expert games per run. `results_*.json` has every board. Model files are not included.
