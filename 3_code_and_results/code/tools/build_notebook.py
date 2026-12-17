"""Builds 1_kaggle_hrm_vs_trm_30min.ipynb with the agent code (tools/nbutil.SCRIPT_FILES) embedded via %%writefile."""
import json, sys, os

from nbutil import writefile_cells

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # minesweeper_hrm_project/
CODE = os.path.join(ROOT, 'code')
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(CODE, 'notebooks', '1_kaggle_hrm_vs_trm_30min.ipynb')
if os.path.exists(OUT) and len(sys.argv) < 2:   # notebooks/ holds the versions that actually ran on Kaggle
    sys.exit(f'{OUT} exists (it is the notebook that ran); pass an output path to write a fresh build')

INTRO = """# HRM vs TRM on Minesweeper

Trains a **~22.6M-parameter HRM** and a **~21.2M-parameter TRM** for **30 minutes each** on the same GPU type, then plays thousands of games on 8 board settings (beginner, intermediate, expert, plus a few unseen sizes and densities).

**Before you run it**
1. Right panel → **Session options → Accelerator → GPU T4 x2.** With two GPUs both models train at the same time (about 1 hour total). With one GPU they train one after the other (about 2 hours).
2. Internet access is not needed.
3. Click **Save Version → Save & Run All (Commit)** so it runs in the background. You can close the tab.
4. When the version finishes, open its **Output** tab and download `hrm.pt`, `trm.pt`, `results_hrm.json`, `results_trm.json`, `log_hrm.txt`, `log_trm.txt`, `summary.csv` and `curves.png`.

**What is identical for both models:** data, board mix, loss, optimizer, learning-rate schedule, EMA, deep supervision (2 segments per move), latent state carried between moves, and the 30-minute training clock (evaluation time is not counted).
**What differs:** only the recurrent core. HRM uses two modules (slow H, fast L) and the one-step gradient. TRM uses one shared network and backpropagates through its whole last recursion.
"""

CHECK = """!nvidia-smi --query-gpu=name,memory.total --format=csv
import torch; print('torch', torch.__version__, '| GPUs:', torch.cuda.device_count())"""

LAUNCH = """import os, sys, subprocess, time, torch

TRAIN_MINUTES = 30                 # training budget per model; evaluation (~15-20 min) comes on top
EXTRA = {'hrm': [], 'trm': []}     # optional overrides, e.g. {'hrm': [], 'trm': ['--T', '3', '--n', '6']} = paper's TRM loop

ngpu = torch.cuda.device_count()
print(f'{ngpu} GPU(s):', [torch.cuda.get_device_name(i) for i in range(ngpu)])


def launch(arch, gpu):
    env = dict(os.environ)
    if gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    cmd = [sys.executable, '-u', 'minesweeper_rm.py', 'train', '--arch', arch,
           '--minutes', str(TRAIN_MINUTES), '--out', '.', *EXTRA[arch]]
    return subprocess.Popen(cmd, stdout=open(f'stdout_{arch}.txt', 'w'), stderr=subprocess.STDOUT, env=env)


def last_line(arch):
    try:
        lines = open(f'stdout_{arch}.txt').read().strip().splitlines()
        return lines[-1] if lines else ''
    except FileNotFoundError:
        return ''


def wait(procs, every=60):
    while any(p.poll() is None for p in procs.values()):
        time.sleep(every)
        for arch in procs:
            print(f"[{time.strftime('%H:%M:%S')}] {arch}: {last_line(arch)}", flush=True)
    for arch, p in procs.items():
        if p.returncode != 0:
            print(open(f'stdout_{arch}.txt').read()[-4000:])
            raise RuntimeError(f'{arch} failed with exit code {p.returncode}')


t0 = time.time()
if ngpu >= 2:   # one model per GPU: same hardware, same wall clock
    wait({'hrm': launch('hrm', 0), 'trm': launch('trm', 1)})
else:           # one GPU (or CPU): one after the other
    for arch in ('hrm', 'trm'):
        wait({arch: launch(arch, 0 if ngpu else None)})
print(f'all done in {(time.time() - t0) / 60:.0f} min')
for arch in ('hrm', 'trm'):
    print(f'---- {arch.upper()} ----')
    print(open(f'log_{arch}.txt').read().split('training done')[-1].strip())"""

SUMMARY = """import json, os
import pandas as pd
import matplotlib.pyplot as plt

R = {a: json.load(open(f'results_{a}.json')) for a in ('hrm', 'trm') if os.path.exists(f'results_{a}.json')}
for a, r in R.items():
    m = r['meta']
    print(f"{a.upper()}: {m['params'] / 1e6:.1f}M params | {m['updates']:,} updates ({m['iters']:,} moves) "
          f"in {m['train_minutes']:.0f} min on {m['device']}")

# Classical numbers quoted in the original comparison: other implementations, so only roughly comparable.
# The MAB table does not state its board sizes; its intermediate number is placed on the standard 16x16/40 row.
CSP = {'Beginner 8x8/10': '~80%', 'Intermediate 15x13/40': '~44%', 'Expert 30x16/99': '~34%'}
MAB = {'Beginner 8x8/10': '77.0%', 'Intermediate 16x16/40': '57.9%', 'Expert 30x16/99': '4.1%'}
rows = []
for name in next(iter(R.values()))['final']:
    row = {'setting': name}
    for a, r in R.items():
        f = r['final'].get(name)
        if f:
            row[f'{a.upper()} win %'] = round(100 * f['win_rate'], 1)
            row[f'{a.upper()} 95% CI'] = f"{100 * f['ci95'][0]:.1f}-{100 * f['ci95'][1]:.1f}"
            row[f'{a.upper()} games'] = f['games']
    row['CSP (paper)'] = CSP.get(name, '')
    row['MAB (paper)'] = MAB.get(name, '')
    rows.append(row)
table = pd.DataFrame(rows).set_index('setting')
table.to_csv('summary.csv')
display(table)

# Learning curves: win rate vs training minutes
COLORS = {'hrm': '#2a78d6', 'trm': '#eb6834'}
INK, MUTED, SURFACE, GRID = '#0b0b0b', '#52514e', '#fcfcfb', '#e4e3df'
boards = ['Beginner 9x9/10', 'Intermediate 16x16/40', 'Expert 30x16/99']
fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), facecolor=SURFACE)
for ax, board in zip(axes, boards):
    ax.set_facecolor(SURFACE)
    ends, xmax = [], 1.0
    for a, r in R.items():
        pts = [(c['train_min'], 100 * c[board]) for c in r['curve']]
        pts.append((r['meta']['train_minutes'], 100 * r['final'][board]['win_rate']))
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=COLORS[a], lw=2, marker='o', ms=6, mec=SURFACE, mew=1.5, label=a.upper())
        ends.append((ys[-1], xs[-1], a))
        xmax = max(xmax, xs[-1])
    if board == 'Expert 30x16/99':
        ax.axhline(34, color=MUTED, lw=1, ls='--')
        ax.text(0.3, 34.8, 'CSP ~34%', color=MUTED, fontsize=9)
    top = max(max(e[0] for e in ends), 34 if board.startswith('Expert') else 0) * 1.15 + 2
    ends.sort()
    for i, (y, x, a) in enumerate(ends):   # direct labels; nudge apart when the two end points are close
        dy = 0 if len(ends) < 2 or abs(ends[1][0] - ends[0][0]) > 0.07 * top else (2 if i == 0 else 13)
        ax.annotate(f'{a.upper()} {y:.1f}%', (x, y), xytext=(7, dy), textcoords='offset points',
                    va='center', fontsize=9, color=INK)
    ax.set_xlim(0, xmax * 1.22)
    ax.set_ylim(0, top)
    ax.set_title(board, color=INK, fontsize=11, loc='left')
    ax.set_xlabel('training minutes', color=MUTED)
    ax.set_ylabel('win rate (%)', color=MUTED)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED)
axes[0].legend(frameon=False, labelcolor=INK, loc='upper left')
fig.suptitle('Win rate vs training time (evaluation time excluded; last point = final evaluation)', x=0.01, ha='left',
             color=INK)
plt.tight_layout()
plt.savefig('curves.png', dpi=130, facecolor=SURFACE)
plt.show()"""

OUTRO = """## What to send back
Download from the **Output** tab: `hrm.pt`, `trm.pt`, `results_hrm.json`, `results_trm.json`, `log_hrm.txt`, `log_trm.txt`, `summary.csv`, `curves.png`.

To test a checkpoint on any other board here on Kaggle (board spec is WIDTHxHEIGHTxMINES):
```
!python minesweeper_rm.py eval --ckpt trm.pt --boards 9x9x10,16x16x40,30x16x99,50x50x500 --games 1000
```"""


def md(src):
    return dict(cell_type='markdown', metadata={}, source=src.splitlines(keepends=True))


def code(src):
    return dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=src.splitlines(keepends=True))


nb = dict(
    cells=[md(INTRO), code(CHECK), *writefile_cells(code), code(LAUNCH), code(SUMMARY),
           md(OUTRO)],
    metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                  language_info=dict(name='python'),
                  kaggle=dict(accelerator='nvidiaTeslaT4', isGpuEnabled=True, isInternetEnabled=False,
                              language='python', sourceType='notebook')),
    nbformat=4, nbformat_minor=4)
json.dump(nb, open(OUT, 'w', encoding='utf-8'), indent=1)
print('wrote', OUT, 'with', len(nb['cells']), 'cells')
