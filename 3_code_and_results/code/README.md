# code/

Everything runs from the project layout as it is now:

```
3_code_and_results/   (formerly minesweeper_hrm_project/)
  code/            this folder (scripts, Kaggle notebooks, tools)
  prototype/       the first CPU experiment: script, its checkpoint, results/
  checkpoints/     trained models (.pt)
  results/         logs, JSON/CSV results, plots, numbered by stage
  figures/         background charts of published win rates (classical vs ML solvers)
  third_party/     PGMS-CSPStrategy.tar.gz (classical solvers, GPL v2)
  requirements.txt torch, pandas, matplotlib
```

## The project in stages

| # | Stage | Code | Checkpoint(s) | Results |
|---|---|---|---|---|
| 1 | CPU prototype: tiny HRM (41.6K params, 3.5 min) | `../prototype/hrm_minesweeper_cpu_prototype.py` | `../prototype/hrm_tiny_41k_cpu_3.5min.pt` | `../prototype/results` |
| 2 | Kaggle, 30 min each: HRM (22.6M) vs TRM (21.2M) | `notebooks/1_kaggle_hrm_vs_trm_30min.ipynb` | `hrm_22.6M_kaggle_30min.pt`, `trm_21.2M_kaggle_30min.pt` | `results/02_kaggle_30min_hrm_vs_trm` |
| 3 | Kaggle, 5 h each: HRM large (22.6M) vs medium (5.7M) | `notebooks/2_kaggle_hrm_large_vs_medium_5h.ipynb` | `hrm_large_22.6M_kaggle_5h.pt`, `hrm_medium_5.7M_kaggle_5h.pt` | `results/03_kaggle_5h_hrm_large_vs_medium` |
| 4 | RTX 4090: continue large and medium about 2.3 h more (7.3 h in total); medium partly trained on its own games | script version not archived | `hrm_large_22.6M_4090_7.3h.pt`, `hrm_medium_onpolicy_5.7M_4090_7.3h.pt` (**best model**) | `results/07_4090_continue` |
| 5 | RTX 4090: continue both about 12 h more (about 19 h in total). Large improved a little; medium kept its 7.3-h weights | script version not archived | 19.2-h large not archived | `results/08_4090_continue_19h` |
| – | Kaggle: continue over 2 more sessions (**prepared, never run**) | `notebooks/3_kaggle_hrm_continue_2_sessions.ipynb` | | |
| – | CPU evaluation on extra board sizes | `minesweeper_rm.py eval` | stage 2 models | `results/04_cpu_extra_boards` |
| – | Classical solver baseline (PGMS) | `classical_benchmark/map/Bench.java` | | `results/05_classical_solvers` |
| – | Speed benchmarks | `tools/bench_speed.py`, `tools/bench_fast.py` | all | `results/06_speed` |

The agent code is in four files, which must stay in the same folder. Run `python minesweeper_rm.py --help` for
every option, including the strategies being tested in [`../../PLAN.md`](../../PLAN.md):

| File | Contents |
|---|---|
| `minesweeper_rm.py` | the main script: environment (rectangles, or boards of any shape via a mask), the HRM core, rule energy and latent optimization, dreaming/value head/search, training, evaluation and the command line (`--arch hrm`, `trm` or `prop`) |
| `trm.py` | the TRM core |
| `prop.py` | the propagation network |
| `models_common.py` | building blocks the cores share (residual conv blocks, RMSNorm, embedding and head, board masks, coarse grids) |

Training and evaluation on varied board shapes use this code from
[`../../4_generalization_branch/code/train_masked.py`](../../4_generalization_branch/code/train_masked.py).

**Notebooks:**
- **The Kaggle notebooks embed a copy of the code.** A fresh build gives each file its own `%%writefile` cell.
- **All three notebooks predate this split.** Each embeds a single `minesweeper_rm.py`.
- **Notebooks 1 and 2 hold the versions that actually ran.** Copies are also in `results/02_*/` and `results/03_*/`.
- **Notebook 3 never ran.** Apart from the split, it matches the current code.

## Tools (run from anywhere; paths resolve relative to the project)

| Command | What it does |
|---|---|
| `python tools/bench_speed.py OUT.json [ckpt_dir]` | full CPU benchmark of all four models (tiny one from `prototype/`) |
| `python tools/bench_fast.py [ckpt_dir]` | quick latency and compute per move |
| (`tools/nbutil.py`) | used by the builders and test runs: which files to embed, and how to unpack them again |
| `python tools/ckpt_info.py CKPT.pt [OUT.json]` | print a checkpoint's settings, metadata and learning curve (no torch needed) |
| `python tools/build_notebook.py [out.ipynb]` | rebuild notebook 1 from the current script |
| `python tools/build_long_notebook.py [out.ipynb]` | rebuild notebook 2 |
| `python tools/build_continue_notebook.py [out.ipynb]` | rebuild notebook 3 |
| `python tools/run_notebook_test.py NB WORKDIR` | dry-run notebook 1 locally with tiny models |
| `python tools/run_long_test.py NB WORKDIR` | same for notebook 2 |
| `python tools/run_continue_test.py NB WORKDIR` | simulate both sessions of notebook 3 |

With no output path, the builders write to `notebooks/<n>_*.ipynb` but refuse to overwrite an existing file, so the
notebooks that ran on Kaggle are never replaced by accident.

## Classical benchmark

```
cd code/classical_benchmark
tar xzf ../../third_party/PGMS-CSPStrategy.tar.gz
javac -cp PGMS-CSPStrategy/pgms.jar -d bench map/Bench.java
java -cp bench:PGMS-CSPStrategy/pgms.jar map.Bench STRATEGY COLUMNS ROWS MINES GAMES WARMUP_GAMES
```
