# Files removed from this branch as duplicates

When the project was organized (Dec 16), everything below was removed here because a byte-identical
copy lives in `../3_code_and_results/`. Links in this branch's `REPORT.md` to these paths now resolve
there instead.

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
