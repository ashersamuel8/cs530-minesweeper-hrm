"""Make `import minesweeper_rm` load the project's main agent code instead of a copy kept here.

The models, environment and strategies live in 3_code_and_results/code (minesweeper_rm.py, models_common.py, trm.py,
prop.py, ff.py). Import this module before them. In the repository that folder is found next to 4_generalization_branch; in
a package built by tools/package_masked.py the same files sit in agent_code/ at the package root.
"""
from pathlib import Path
import sys

_HERE = Path(__file__).resolve().parent
CANDIDATES = (_HERE.parent / "agent_code", _HERE.parents[1] / "3_code_and_results" / "code")
for DIR in CANDIDATES:
    if (DIR / "minesweeper_rm.py").is_file():
        break
else:
    raise ImportError("main agent code not found in: " + ", ".join(map(str, CANDIDATES)))
if str(DIR) not in sys.path:
    sys.path.insert(0, str(DIR))
FILES = tuple(DIR / n for n in ("minesweeper_rm.py", "models_common.py", "trm.py", "prop.py", "ff.py"))
