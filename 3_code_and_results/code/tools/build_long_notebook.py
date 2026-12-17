"""Builds 2_kaggle_hrm_large_vs_medium_5h.ipynb (5-hour HRM scaling run) with the agent code (tools/nbutil.SCRIPT_FILES) embedded via %%writefile."""
import json, sys, os

from nbutil import writefile_cells

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # minesweeper_hrm_project/
CODE = os.path.join(ROOT, 'code')
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(CODE, 'notebooks', '2_kaggle_hrm_large_vs_medium_5h.ipynb')
if os.path.exists(OUT) and len(sys.argv) < 2:   # notebooks/ holds the versions that actually ran on Kaggle
    sys.exit(f'{OUT} exists (it is the notebook that ran); pass an output path to write a fresh build')

INTRO = """# HRM on Minesweeper: long run (about 7 hours)

Trains two HRM agents for **5 hours each**, one per GPU, then evaluates them on 8 board settings and tests whether extra thinking per move helps.

| run | params | width | learning rate | why |
|---|---|---|---|---|
| `hrm_large` | 22.6M | 384 channels | 3e-4 | same model as the 30-minute run, 10x the training |
| `hrm_medium` | 5.7M | 192 channels | 6e-4 | same depth, half the width; cheaper steps give it ~4x more updates |

Everything else is identical: training data, loss, deep supervision, latent state carried between moves, and the 5-hour training clock (evaluation time is not counted). A learning-curve checkpoint is taken every 30 minutes, and the model file is saved at each one, so a crash late in the run still leaves a usable model.

**Before you run it**
1. Right panel → **Session options → Accelerator → GPU T4 x2.** This needs two GPUs; with one GPU only `hrm_large` runs.
2. Check you have **at least 7-8 hours of GPU quota** left this week (shown near the accelerator setting). Kaggle stops a run after 12 hours; this one needs about 7.
3. Internet access is not needed.
4. Click **Save Version → Save & Run All (Commit)**, then close the tab.
5. When it finishes, open the version's **Output** tab and download everything (the zip is fine).

To compare TRM again instead, swap the `RUNS` entries in the launcher cell (instructions are in the comment there).
"""

CHECK = """!nvidia-smi --query-gpu=name,memory.total --format=csv
import torch; print('torch', torch.__version__, '| GPUs:', torch.cuda.device_count())"""

LAUNCH = """import os, sys, subprocess, time, torch

TRAIN_MINUTES = 300                # 5 hours of training per run; evaluation (~1.5 h) comes on top
RUNS = {                           # name -> arguments. One run per GPU.
    'hrm_large':  ['--arch', 'hrm', '--d', '384', '--blocks', '4', '--lr', '3e-4'],   # 22.6M params
    'hrm_medium': ['--arch', 'hrm', '--d', '192', '--blocks', '4', '--lr', '6e-4'],   #  5.7M params
    # TRM instead of one of them, e.g.: 'trm': ['--arch', 'trm', '--lr', '3e-4'],
}
COMMON = ['--minutes', str(TRAIN_MINUTES), '--eval_every', '30', '--eval_scale', '2', '--warmup', '500',
          '--log_every', '200', '--out', '.']

ngpu = torch.cuda.device_count()
print(f'{ngpu} GPU(s):', [torch.cuda.get_device_name(i) for i in range(ngpu)])


def launch(name, args, gpu):
    env = dict(os.environ)
    if gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    cmd = [sys.executable, '-u', 'minesweeper_rm.py', 'train', '--name', name, *args, *COMMON]
    return subprocess.Popen(cmd, stdout=open(f'stdout_{name}.txt', 'w'), stderr=subprocess.STDOUT, env=env)


def last_line(name):
    try:
        lines = open(f'stdout_{name}.txt').read().strip().splitlines()
        return lines[-1] if lines else ''
    except FileNotFoundError:
        return ''


def wait(procs, every=300):
    while any(p.poll() is None for p in procs.values()):
        time.sleep(every)
        for name in procs:
            print(f"[{time.strftime('%H:%M:%S')}] {name}: {last_line(name)}", flush=True)
    for name, p in procs.items():
        if p.returncode != 0:
            print(open(f'stdout_{name}.txt').read()[-4000:])
            raise RuntimeError(f'{name} failed with exit code {p.returncode}')


t0 = time.time()
runs = list(RUNS.items())
if ngpu >= len(runs):              # one run per GPU: same hardware, same wall clock
    wait({name: launch(name, args, i) for i, (name, args) in enumerate(runs)})
elif ngpu == 1:                    # running both one after the other would exceed Kaggle's 12-hour limit
    print(f'Only 1 GPU: running {runs[0][0]} only. Pick "GPU T4 x2" to run all of {list(RUNS)}.')
    wait({runs[0][0]: launch(runs[0][0], runs[0][1], 0)})
else:                              # no GPU (local debugging): one after the other on CPU
    for name, args in runs:
        wait({name: launch(name, args, None)})
print(f'all done in {(time.time() - t0) / 3600:.1f} h')
for name, _ in runs:
    if os.path.exists(f'log_{name}.txt'):
        print(f'---- {name} ----')
        print(open(f'log_{name}.txt').read().split('training done')[-1].strip())"""

SUMMARY = """import glob, json
import pandas as pd
import matplotlib.pyplot as plt

R = {f[len('results_'):-len('.json')]: json.load(open(f)) for f in sorted(glob.glob('results_*.json'))}
for n, r in R.items():
    m = r['meta']
    print(f"{n}: {m['arch'].upper()} {m['params'] / 1e6:.1f}M params | lr {m['lr']} | {m['updates']:,} updates in "
          f"{m['train_minutes'] / 60:.1f} h on {m['device']} | final evaluation with {m['weights']} weights")

# Classical numbers quoted in the original comparison: other implementations, so only roughly comparable.
# The MAB table does not state its board sizes; its intermediate number is placed on the standard 16x16/40 row.
CSP = {'Beginner 8x8/10': '~80%', 'Intermediate 15x13/40': '~44%', 'Expert 30x16/99': '~34%'}
MAB = {'Beginner 8x8/10': '77.0%', 'Intermediate 16x16/40': '57.9%', 'Expert 30x16/99': '4.1%'}
PREV = {'Beginner 8x8/10': 73.5, 'Beginner 9x9/10': 87.7, 'Intermediate 16x16/40': 59.5, 'Intermediate 15x13/40': 19.9,
        'Expert 30x16/99': 4.3, 'Dense 16x16/50': 21.5, 'Expert-lite 30x16/80': 34.3, 'Large 24x24/90': 44.1}
rows = []
for b in dict.fromkeys(b for r in R.values() for b in r['final']):
    row = {'setting': b}
    for n, r in R.items():
        f = r['final'].get(b)
        if f:
            row[f'{n} win %'] = round(100 * f['win_rate'], 1)
            row[f'{n} 95% CI'] = f"{100 * f['ci95'][0]:.1f}-{100 * f['ci95'][1]:.1f}"
    row['30-min HRM'] = PREV.get(b, '')
    row['CSP (paper)'] = CSP.get(b, '')
    row['MAB (paper)'] = MAB.get(b, '')
    rows.append(row)
table = pd.DataFrame(rows).set_index('setting')
table.to_csv('summary.csv')
display(table)

# Test-time variants: more segments per move (more thinking) and a stricter reveal threshold (more caution)
pct = lambda x: f"{100 * x['win_rate']:.1f}% (n={x['games']})" if x else ''
trows = []
for n, r in R.items():
    for b in dict.fromkeys(t['board'] for t in r.get('ttc', [])):
        m = r['meta']
        row = {'run': n, 'board': b, f"segments {m['segments']}, thr {m['thr']:g} (default)": pct(r['final'].get(b))}
        for t in r['ttc']:
            if t['board'] == b:
                row[f"segments {t['segments']}, thr {t['thr']:g}"] = pct(t)
        trows.append(row)
if trows:
    tt = pd.DataFrame(trows).set_index(['run', 'board'])
    tt.to_csv('test_time.csv')
    display(tt)

# Learning curves: win rate vs training hours (top) and vs number of updates (bottom)
PALETTE = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']          # fixed order, one colour per run
INK, MUTED, SURFACE, GRID = '#0b0b0b', '#52514e', '#fcfcfb', '#e4e3df'
boards = ['Beginner 9x9/10', 'Intermediate 16x16/40', 'Expert 30x16/99']
fig, axes = plt.subplots(2, 3, figsize=(15, 8.4), facecolor=SURFACE)
for row, (xkey, xlabel) in enumerate([('hours', 'training hours'), ('kupd', 'updates (thousands)')]):
    for ax, board in zip(axes[row], boards):
        ax.set_facecolor(SURFACE)
        ends = []
        for i, (n, r) in enumerate(R.items()):
            pts = [(c['train_min'] / 60 if xkey == 'hours' else c['updates'] / 1000, 100 * c[board]) for c in r['curve']]
            m = r['meta']
            if board in r['final']:
                pts.append((m['train_minutes'] / 60 if xkey == 'hours' else m['updates'] / 1000,
                            100 * r['final'][board]['win_rate']))
            if not pts:
                continue
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=PALETTE[i % 4], lw=2, marker='o', ms=6, mec=SURFACE, mew=1.5, label=n)
            ends.append([xs[-1], ys[-1], n])
        if board.startswith('Expert'):
            ax.axhline(34, color=MUTED, lw=1, ls='--')
            ax.annotate('CSP ~34%', (0, 34), xycoords=('axes fraction', 'data'), xytext=(4, 3),
                        textcoords='offset points', va='bottom', color=MUTED, fontsize=9)
        top = max([e[1] for e in ends] + [34 if board.startswith('Expert') else 0]) * 1.15 + 2
        last = -1e9                                               # direct labels, spread apart when close
        for x, y, n in sorted(ends, key=lambda e: e[1]):
            last = max(y, last + 0.07 * top)
            ax.annotate(f'{n} {y:.1f}%', (x, last), xytext=(7, 0), textcoords='offset points', va='center',
                        fontsize=9, color=INK)
        ax.set_xlim(0, max([e[0] for e in ends] + [1]) * 1.3)
        ax.set_ylim(0, top)
        ax.set_title(board, color=INK, fontsize=11, loc='left')
        ax.set_xlabel(xlabel, color=MUTED)
        ax.set_ylabel('win rate (%)', color=MUTED)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        for s in ('left', 'bottom'):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=MUTED)
axes[0][0].legend(frameon=False, labelcolor=INK, loc='lower right')
fig.suptitle('Win rate during training (live weights; last point = final evaluation)', x=0.01, ha='left', color=INK)
plt.tight_layout()
plt.savefig('curves.png', dpi=130, facecolor=SURFACE)
plt.show()"""

OUTRO = """## What to send back
Download everything from the **Output** tab (the zip is fine): `hrm_large.pt`, `hrm_medium.pt`, `results_*.json`, `log_*.txt`, `stdout_*.txt`, `summary.csv`, `test_time.csv`, `curves.png`.

If the run was stopped early, the `.pt` and `results_*.json` files still hold the last 30-minute checkpoint.
"""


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
