"""Builds 3_kaggle_hrm_continue_2_sessions.ipynb: continue hrm_large / hrm_medium over two ~9.6-hour Kaggle sessions."""
import json, sys, os

from nbutil import writefile_cells

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # minesweeper_hrm_project/
CODE = os.path.join(ROOT, 'code')
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(CODE, 'notebooks', '3_kaggle_hrm_continue_2_sessions.ipynb')
if os.path.exists(OUT) and len(sys.argv) < 2:   # notebooks/ holds the versions that actually ran on Kaggle
    sys.exit(f'{OUT} exists (it is the notebook that ran); pass an output path to write a fresh build')

INTRO = """# HRM on Minesweeper: keep training (2 sessions, about 20 hours)

Continues the two 5-hour models (`hrm_large`, `hrm_medium`) for **about 8.25 more training hours per session**. Each session takes **about 9.6 hours** in total (training plus evaluation), so two sessions use about 19-20 hours.

Each session is complete on its own. It starts from the best checkpoint it can find, runs a full learning-rate cycle that ends with a cool-down, and finishes with a full evaluation. If you only run session 1, you still get a finished, evaluated model. The notebook picks its starting point automatically:
- **Session 1:** from the 5-hour results you upload as a dataset.
- **Session 2:** from session 1's output.
- **If a session was cut off:** it resumes the unfinished run from its last hourly save.

### One-time setup: upload the 5-hour results as a dataset
1. Left sidebar → **Datasets** → **+ New Dataset**.
2. Drag in **`results (2).zip`** (the output of the 5-hour run), give it a title such as `minesweeper-hrm-5h`, and click **Create**. Private is fine.

### Session 1
1. **+ Create → New Notebook → File → Import Notebook**, and pick this `.ipynb`.
2. Right panel → **Input → + Add Input → Datasets → Your Datasets →** `minesweeper-hrm-5h` → click **+**.
3. **Session options → Accelerator → GPU T4 x2.**
4. **Save Version → Save & Run All (Commit).** It takes about 9.6 hours.
5. Afterwards, check the GPU quota meter. If it went down by about 10 hours, run session 2. If it went down by about 20 (Kaggle counting both GPUs), stop here: session 1's results are complete.

### Session 2
1. Import this `.ipynb` again as a **new** notebook.
2. **Input → + Add Input → Notebooks → Your Work →** the session 1 notebook → **+**. This attaches its output.
3. **GPU T4 x2 → Save Version → Save & Run All (Commit).** About 9.6 hours.
4. Download the **Output** zip and send it over.
"""

CHECK = """!nvidia-smi --query-gpu=name,memory.total --format=csv
import torch; print('torch', torch.__version__, '| GPUs:', torch.cuda.device_count())"""

SETUP = """import glob, json, os, shutil, zipfile

INPUT = os.environ.get('MS_INPUT', '/kaggle/input')        # Kaggle's read-only input folder
UNZIP = os.environ.get('MS_UNZIP', '/tmp/ms_inputs')        # uploaded .zip files are extracted here
NAMES = ['hrm_large', 'hrm_medium']

os.makedirs(UNZIP, exist_ok=True)
for z in glob.glob(f'{INPUT}/**/*.zip', recursive=True):     # in case Kaggle kept the upload as a zip
    zipfile.ZipFile(z).extractall(os.path.join(UNZIP, os.path.basename(z)[:-4]))
ROOTS = [INPUT, UNZIP]


def find(pattern):
    return sorted({p for r in ROOTS for p in glob.glob(f'{r}/**/{pattern}', recursive=True)})


os.makedirs('history', exist_ok=True)
START = {}
for name in NAMES:
    best, resume = None, None
    for pt in find(f'{name}.pt'):
        d = os.path.dirname(pt)
        if not os.path.exists(f'{d}/results_{name}.json'):
            continue
        r = json.load(open(f'{d}/results_{name}.json'))
        m = r['meta']
        if m.get('partial'):                                  # a session that was cut off: continue it if possible
            if os.path.exists(f'{d}/{name}_state.pt') and (resume is None or m['updates'] > resume[1]):
                resume = (pt, m['updates'], d)
            continue
        if r.get('final'):                                    # a finished stage: candidate start + history entry
            shutil.copy(f'{d}/results_{name}.json', f"history/results_{name}_{m['updates']}.json")
            if best is None or m['updates'] > best[1]:
                best = (pt, m['updates'])
    for h in find(f'history/results_{name}_*.json'):          # stages recorded by earlier sessions
        if not os.path.exists(f'history/{os.path.basename(h)}'):
            shutil.copy(h, 'history/')
    if resume and (best is None or resume[1] > best[1]):
        shutil.copy(f'{resume[2]}/{name}_state.pt', f'{name}_state.pt')
        if os.path.exists(f'{resume[2]}/log_{name}.txt'):
            shutil.copy(f'{resume[2]}/log_{name}.txt', f'log_{name}.txt')
        START[name] = resume[0]                               # --init is ignored while a resume state exists
        print(f'{name}: resuming an unfinished session at {resume[1]:,} updates')
    elif best:
        START[name] = best[0]
        print(f'{name}: new training cycle from {best[0]} ({best[1]:,} updates so far)')
    else:
        raise FileNotFoundError(f'No finished checkpoint for {name} under {INPUT}. Add the 5-hour results dataset '
                                "(or the previous session's notebook output) with + Add Input.")
print('history:', sorted(os.listdir('history')))"""

LAUNCH = """import os, sys, subprocess, time, torch

SESSION_TRAIN_HOURS = 8.25         # training per model this session; evaluation adds ~1.3 h -> ~9.6 h in total
RUNS = {                           # name -> learning rate for this cycle (half of the first run's peak)
    'hrm_large':  ['--lr', '1.5e-4'],
    'hrm_medium': ['--lr', '3e-4'],
}
COMMON = ['--arch', 'hrm', '--minutes', str(SESSION_TRAIN_HOURS * 60), '--eval_every', '60', '--eval_scale', '2',
          '--warmup', '1000', '--ema', '0.9995', '--no_ttc', '--resume', '--log_every', '500', '--out', '.']

ngpu = torch.cuda.device_count()
print(f'{ngpu} GPU(s):', [torch.cuda.get_device_name(i) for i in range(ngpu)])


def launch(name, gpu):
    env = dict(os.environ)
    if gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    cmd = [sys.executable, '-u', 'minesweeper_rm.py', 'train', '--name', name, '--init', START[name], *RUNS[name],
           *COMMON]
    return subprocess.Popen(cmd, stdout=open(f'stdout_{name}.txt', 'a'), stderr=subprocess.STDOUT, env=env)


def last_line(name):
    try:
        lines = open(f'stdout_{name}.txt').read().strip().splitlines()
        return lines[-1] if lines else ''
    except FileNotFoundError:
        return ''


def wait(procs, every=600):
    while any(p.poll() is None for p in procs.values()):
        time.sleep(every)
        for name in procs:
            print(f"[{time.strftime('%H:%M:%S')}] {name}: {last_line(name)}", flush=True)
    for name, p in procs.items():
        if p.returncode != 0:
            print(open(f'stdout_{name}.txt').read()[-4000:])
            raise RuntimeError(f'{name} failed with exit code {p.returncode}')


t0 = time.time()
names = list(RUNS)
if ngpu >= len(names):             # one run per GPU
    wait({name: launch(name, i) for i, name in enumerate(names)})
elif ngpu == 1:                    # both in one session would exceed Kaggle's 12-hour limit
    print(f'Only 1 GPU: running {names[0]} only. Pick "GPU T4 x2" to run both.')
    wait({names[0]: launch(names[0], 0)})
else:                              # no GPU (local debugging)
    for name in names:
        wait({name: launch(name, None)})
print(f'all done in {(time.time() - t0) / 3600:.1f} h')
for name in names:
    if os.path.exists(f'log_{name}.txt'):
        print(f'---- {name} ----')
        print(open(f'log_{name}.txt').read().split('training done')[-1].strip())"""

SUMMARY = """import glob, json, os
import pandas as pd
import matplotlib.pyplot as plt

NAMES = ['hrm_large', 'hrm_medium']
R = {n: json.load(open(f'results_{n}.json')) for n in NAMES if os.path.exists(f'results_{n}.json')}
HIST = {n: sorted((json.load(open(f)) for f in glob.glob(f'history/results_{n}_*.json')),
                  key=lambda r: r['meta']['updates']) for n in NAMES}


def stages(n):                     # finished stages of run n, oldest first (earlier sessions + this one)
    cur = R[n]
    return [h for h in HIST[n] if h['meta']['updates'] < cur['meta']['updates']] + ([cur] if cur['final'] else [])


for n, r in R.items():
    m = r['meta']
    print(f"{n}: {m['params'] / 1e6:.1f}M params | {m['updates']:,} updates, {m['train_minutes'] / 60:.1f} training hours "
          f"in total | this session: {m['phase_updates']:,} updates, lr {m['lr']}, final weights {m['weights']}")

# Classical numbers quoted in the original comparison: other implementations, so only roughly comparable.
CSP = {'Beginner 8x8/10': '~80%', 'Intermediate 15x13/40': '~44%', 'Expert 30x16/99': '~34%'}
MAB = {'Beginner 8x8/10': '77.0%', 'Intermediate 16x16/40': '57.9%', 'Expert 30x16/99': '4.1%'}
boards = list(dict.fromkeys(b for n in R for s in stages(n) for b in s['final']))
rows = []
for b in boards:
    row = {'setting': b}
    for n in R:
        for s in stages(n):
            f = s['final'].get(b)
            if f:
                row[f"{n} {s['meta']['train_minutes'] / 60:.1f}h"] = round(100 * f['win_rate'], 1)
        f = R[n]['final'].get(b)
        if f:
            row[f'{n} 95% CI (latest)'] = f"{100 * f['ci95'][0]:.1f}-{100 * f['ci95'][1]:.1f}"
    row['CSP (paper)'] = CSP.get(b, '')
    row['MAB (paper)'] = MAB.get(b, '')
    rows.append(row)
table = pd.DataFrame(rows).set_index('setting')
table.to_csv('summary.csv')
display(table)

# Learning curves: live-weight checkpoints (lines) and each stage's final evaluation with averaged weights (diamonds)
PALETTE = ['#2a78d6', '#eb6834']
INK, MUTED, SURFACE, GRID = '#0b0b0b', '#52514e', '#fcfcfb', '#e4e3df'
show = ['Beginner 9x9/10', 'Intermediate 16x16/40', 'Expert 30x16/99']
fig, axes = plt.subplots(2, 3, figsize=(15, 8.6), facecolor=SURFACE)
for row, (xkey, xlabel) in enumerate([('hours', 'training hours (all sessions)'), ('kupd', 'updates (thousands)')]):
    X = (lambda m: m['train_minutes'] / 60) if xkey == 'hours' else (lambda m: m['updates'] / 1000)
    for ax, board in zip(axes[row], show):
        ax.set_facecolor(SURFACE)
        ends, xmax = [], 1.0
        for i, n in enumerate(R):
            col = PALETTE[i % 2]
            pts = [((c['train_min'] / 60) if xkey == 'hours' else c['updates'] / 1000, 100 * c[board])
                   for c in R[n]['curve']]
            if pts:
                ax.plot(*zip(*pts), color=col, lw=2, marker='o', ms=5, mec=SURFACE, mew=1.2, label=f'{n} (live weights)')
            fin = [(X(s['meta']), 100 * s['final'][board]['win_rate']) for s in stages(n) if board in s['final']]
            if fin:
                ax.scatter(*zip(*fin), marker='D', s=48, facecolor=SURFACE, edgecolor=col, linewidth=2, zorder=3,
                           label=f'{n} final (averaged weights)')
            for s in stages(n)[:-1]:                          # where a new training cycle started
                ax.axvline(X(s['meta']), color=GRID, lw=1.2, ls='--', zorder=0)
            last = fin[-1] if fin else (pts[-1] if pts else None)
            if last:
                ends.append([last[0], last[1], n])
            xmax = max([xmax] + [p[0] for p in pts + fin])
        if board.startswith('Expert'):
            ax.axhline(34, color=MUTED, lw=1, ls='--')
            ax.annotate('CSP ~34%', (0, 34), xycoords=('axes fraction', 'data'), xytext=(4, 3),
                        textcoords='offset points', va='bottom', color=MUTED, fontsize=9)
        top = max([e[1] for e in ends] + [34 if board.startswith('Expert') else 0]) * 1.15 + 2
        lab = -1e9
        for x, y, n in sorted(ends, key=lambda e: e[1]):     # direct labels, spread apart when close
            lab = max(y, lab + 0.07 * top)
            ax.annotate(f'{n} {y:.1f}%', (x, lab), xytext=(8, 0), textcoords='offset points', va='center',
                        fontsize=9, color=INK)
        ax.set_xlim(0, xmax * 1.3)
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
axes[0][0].legend(frameon=False, labelcolor=INK, loc='lower right', fontsize=8)
fig.suptitle('Win rate across all training (dashed verticals = start of a new training cycle)', x=0.01, ha='left',
             color=INK)
plt.tight_layout()
plt.savefig('curves.png', dpi=130, facecolor=SURFACE)
plt.show()"""

OUTRO = """## What to send back
After the last session, download the **Output** tab as a zip. It contains `hrm_large.pt`, `hrm_medium.pt`, `results_*.json`, `history/`, `log_*.txt`, `stdout_*.txt`, `summary.csv` and `curves.png`.
"""


def md(src):
    return dict(cell_type='markdown', metadata={}, source=src.splitlines(keepends=True))


def code(src):
    return dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=src.splitlines(keepends=True))


nb = dict(
    cells=[md(INTRO), code(CHECK), *writefile_cells(code), code(SETUP), code(LAUNCH),
           code(SUMMARY), md(OUTRO)],
    metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                  language_info=dict(name='python'),
                  kaggle=dict(accelerator='nvidiaTeslaT4', isGpuEnabled=True, isInternetEnabled=False,
                              language='python', sourceType='notebook')),
    nbformat=4, nbformat_minor=4)
json.dump(nb, open(OUT, 'w', encoding='utf-8'), indent=1)
print('wrote', OUT, 'with', len(nb['cells']), 'cells')
