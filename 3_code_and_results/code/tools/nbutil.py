"""Helpers shared by the notebook builders (build_*.py) and the local notebook tests (run_*_test.py).

The agent code is split over several files (SCRIPT_FILES). A built notebook embeds each one in its own
`%%writefile <name>` cell, right after the GPU-check cell. Notebooks built before the split (the ones that ran on
Kaggle) have a single `%%writefile minesweeper_rm.py` cell; write_embedded() handles both.
"""
import os

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))    # minesweeper_hrm_project/code
SCRIPT_FILES = ['models_common.py', 'trm.py', 'prop.py', 'minesweeper_rm.py']    # dependencies first


def script_sources():
    """[(filename, source)] for every file the notebook must write before it can run minesweeper_rm.py."""
    return [(f, open(os.path.join(CODE, f), encoding='utf-8').read()) for f in SCRIPT_FILES]


def writefile_cells(code):
    """One notebook code cell per script file; `code` is the builder's cell constructor."""
    return [code(f'%%writefile {f}\n' + src) for f, src in script_sources()]


def write_embedded(cells):
    """Write the `%%writefile` cells that follow cells[0] into the current folder, as Jupyter would.

    Returns the remaining code cells (the GPU-check cell is cells[0] and is not included), so callers index the
    launch cell as rest[0], the next one as rest[1], and so on, whatever the number of embedded files.
    """
    i = 1
    while i < len(cells) and cells[i].startswith('%%writefile '):
        head, body = cells[i].split('\n', 1)
        open(head[len('%%writefile '):].strip(), 'w', encoding='utf-8').write(body)
        i += 1
    assert os.path.exists('minesweeper_rm.py'), 'notebook does not embed minesweeper_rm.py'
    return cells[i:]
