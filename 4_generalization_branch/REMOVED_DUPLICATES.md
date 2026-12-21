# Files removed from this branch as duplicates

When the project was organized (Dec 16), everything below was removed here because a byte-identical
copy lives in `../3_code_and_results/`. (This branch's `REPORT.md` was later reduced to the generalization work
only; the main report is `../3_code_and_results/REPORT.md`.)

| Removed here | Identical copy in `../3_code_and_results/` |
|---|---|
| `checkpoints/` (5 models, ~430 MB) | `checkpoints/` (same file names) |
| `results/01_cpu_prototype/` | `prototype/results/` |
| `results/02_*` … `results/06_*` | `results/02_*` … `results/06_*` (same names) |
| `code/notebooks/1_*, 2_*, 3_*.ipynb` | `code/notebooks/` (same names) |

No code in this branch loads these by path. Kept on purpose: `third_party/PGMS-CSPStrategy.tar.gz`
(`code/random_boards/benchmark.py` extracts it), `results/08_generalization_v1/sources/` (frozen copy
of the generator for the release), and the masked-training smoke checkpoints in `results/09_*`.

This branch's `results/07_*`/`08_*` are different experiments from the main folder's 07/08.

## Dec 21: the agent code

This branch had its own older copy of `code/minesweeper_rm.py` (environment and HRM/TRM models, plus mask support
for boards of any shape) and of the Kaggle/benchmark scripts in `code/tools/`. The mask support was ported into the
main agent code in `../3_code_and_results/code/`, which also has all the later strategies, and the copies were removed:

| Removed here | Now |
|---|---|
| `code/minesweeper_rm.py` | `../3_code_and_results/code/minesweeper_rm.py` (+ `models_common.py`, `trm.py`, `prop.py`), imported through `code/agent_code.py` |
| `code/tools/bench_*.py`, `build_*notebook.py`, `run_*_test.py` | newer versions in `../3_code_and_results/code/tools/` |

The masked-training smoke checkpoints in `results/09_*` were made with the old copy; their weights load unchanged.
`dist/minesweeper_masked_ilab.tar.gz` (git-ignored) was rebuilt with `code/tools/package_masked.py` after this change and
bundles the main agent code in `agent_code/`; the Nov 20 build is kept beside it as `*_old-2026-11-20.tar.gz`.
