"""Builds learned_guessing_kaggle.ipynb (code embedded) and kaggle_upload/learned_guessing_data.zip (checkpoint + data)."""
import glob
import json
import os
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, '..', 'code')
CKPT = os.path.join(HERE, '..', 'checkpoints', 'hrm_medium_onpolicy_5.7M_4090_7.3h.pt')
FILES = [(CODE, 'models_common.py'), (CODE, 'trm.py'), (CODE, 'minesweeper_rm.py'), (HERE, 'exact_fast.py'),
         (HERE, 'make_data.py'), (HERE, 'learned_guessing.py')]

INTRO = """# Learned guessing on the frozen medium HRM vs the exact-probability guesser

Every player opens all provably safe cells with an exact solver and **differs only when it has to guess**. All players get the **same expert boards** (30x16, 99 mines), so differences are paired.

| Player | How it guesses | Where it runs |
|---|---|---|
| `greedy` | lowest exact mine probability (**the baseline**) | already played, in the dataset |
| `corner` | same, ties go to corners and edges | already played |
| `two_step` | exact chance of surviving this click and the next | already played |
| `scalar_value` | learned lookahead from ten solver numbers, **no HRM** (control) | already played |
| `outcome` | outcome head on the frozen HRM: log P(safe) + lambda x entropy of the number | this notebook |
| `value` | **value head on the frozen HRM + one-step lookahead** (main result) | this notebook |
| `hrm_alone` | the frozen HRM with its own policy, no solver | this notebook |

**Main comparison, fixed in advance:** `value` against `greedy`. **But read `value` against `two_step` too:** `two_step` uses no learning and already beats `greedy` by about 4 points on these boards, so only a win over `two_step` shows that learning helped.

### How to run (about 75 minutes on T4 x2)
1. **Datasets -> + New Dataset** -> drag in `learned_guessing_data.zip` -> Create (private is fine).
2. **+ Create -> New Notebook -> File -> Import Notebook** -> this file.
3. Right panel: **+ Add Input -> Your Datasets** -> the dataset from step 1.
4. **Session options -> Accelerator -> GPU T4 x2.**
5. **Save Version -> Save & Run All (Commit).** You can close the tab.
6. When it finishes, open the version's **Output** and download `results.json`, `summary.csv` and `learned_guessing.png`.
"""

SETUP = """import glob, os, zipfile
INPUT, UNZIP = os.environ.get('MS_INPUT', '/kaggle/input'), os.environ.get('MS_UNZIP', '/tmp/ms_inputs')
for z in glob.glob(f'{INPUT}/**/*.zip', recursive=True):      # in case Kaggle kept the upload as a zip
    zipfile.ZipFile(z).extractall(UNZIP)
def find(name):
    hits = [p for r in (INPUT, UNZIP) for p in glob.glob(f'{r}/**/{name}', recursive=True)]
    assert hits, f'{name} not found: attach the learned_guessing_data dataset with + Add Input'
    return hits[0]
CKPT, DATA = find('hrm_medium_onpolicy_5.7M_4090_7.3h.pt'), os.path.dirname(find('exact_players_000000.npz'))
print(CKPT, DATA, sorted(os.listdir(DATA)), sep='\\n')"""

CHECK = """import os, torch
print('torch', torch.__version__, '| CPUs', os.cpu_count(), '| GPUs', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
assert torch.cuda.is_available() or os.environ.get('MS_ARGS'), 'No GPU: Session options -> Accelerator -> GPU T4 x2'"""

RUN = """import subprocess, sys
# Time boxes in minutes. Raise eval_minutes for tighter error bars; nothing else needs to change.
ARGS = ['--outcome_minutes', '4', '--value_minutes', '14', '--outcome_eval_minutes', '5', '--eval_minutes', '45']
ARGS = os.environ['MS_ARGS'].split() if os.environ.get('MS_ARGS') else ARGS
p = subprocess.Popen([sys.executable, '-u', 'learned_guessing.py', '--data', DATA, '--ckpt', CKPT, '--out', '.', *ARGS],
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end='', flush=True)
assert p.wait() == 0, 'the run failed: see the messages above'"""

REPORT = """import json, pandas as pd, matplotlib.pyplot as plt
R = json.load(open('results.json'))
P = R['players']
t = pd.DataFrame([dict(player=k, boards=r['boards'], win=100 * r['win'], greedy_same_boards=100 * r['greedy_win'], diff=r['diff_points'],
                       lo=r['diff_ci95'][0], hi=r['diff_ci95'][1], p=r['p']) for k, r in P.items()])
t.to_csv('summary.csv', index=False)
display(t.assign(p=t.p.map('{:.2g}'.format)).round(2))
s = t[~t.player.isin(['greedy', 'hrm_alone'])].iloc[::-1]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].errorbar(s['diff'], s.player, xerr=[s['diff'] - s.lo, s.hi - s['diff']], fmt='o', capsize=4, color='#2a6fbb')
ax[0].axvline(0, color='gray', lw=1)
ax[0].set(xlabel='expert win rate minus greedy, points (95% CI, same boards)', title='Does the guessing rule change the win rate?')
c = R['training']['value']['calibration']
ax[1].plot([0, 1], [0, 1], color='gray', lw=1)
ax[1].plot([x[0] for x in c], [x[1] for x in c], 'o-', color='#2a6fbb')
ax[1].set(xlabel='value head prediction', ylabel='actual win rate', title='Value head on held-out games')
plt.tight_layout(); plt.savefig('learned_guessing.png', dpi=150); plt.show()

def say(name, r, ref):
    lo, hi = r['diff_ci95']
    verdict = 'better' if lo > 0 else 'worse' if hi < 0 else 'no detectable difference'
    print(f"{name} vs {ref}: {r['diff_points']:+.2f} points (95% CI {lo:+.2f} to {hi:+.2f}), p = {r['p']:.3g}, {r['boards']} boards -> {verdict}")
v = P['value']
print('MAIN RESULT'); say('value', v, 'greedy')
print('\\nIs it the learning, or just looking ahead?'); say('value', v['vs_two_step'], 'two_step')
if 'vs_scalar_value' in v:
    print('\\nDoes the HRM itself add anything?'); say('value', v['vs_scalar_value'], 'scalar_value')
print(f"\\nvalue passed over the safest cell in {100 * v['not_safest_share']:.0f}% of its guesses ({v['guesses_per_game']:.1f} guesses per game). "
      f"Total run time {R['minutes']:.0f} min.")"""


def cell(kind, src):
    c = dict(cell_type=kind, metadata={}, source=src.splitlines(keepends=True), id=f'c{cell.n:02d}')
    cell.n += 1
    return dict(c, execution_count=None, outputs=[]) if kind == 'code' else c


cell.n = 0


def main():
    cells = [cell('markdown', INTRO), cell('code', CHECK)]
    cells += [cell('code', f'%%writefile {f}\n' + open(os.path.join(d, f), encoding='utf-8').read()) for d, f in FILES]
    cells += [cell('code', c) for c in (SETUP, RUN, REPORT)]
    nb = dict(nbformat=4, nbformat_minor=5, cells=cells, metadata=dict(
        kernelspec=dict(name='python3', display_name='Python 3', language='python'), language_info=dict(name='python'),
        kaggle=dict(accelerator='nvidiaTeslaT4', isGpuEnabled=True, isInternetEnabled=False, language='python', sourceType='notebook')))
    out = os.path.join(HERE, 'learned_guessing_kaggle.ipynb')
    json.dump(nb, open(out, 'w', encoding='utf-8'), indent=1)
    print('wrote', out)
    if '--notebook-only' in sys.argv:
        return
    os.makedirs(os.path.join(HERE, 'kaggle_upload'), exist_ok=True)
    z = os.path.join(HERE, 'kaggle_upload', 'learned_guessing_data.zip')
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_STORED) as f:
        f.write(CKPT, os.path.basename(CKPT))
        for p in sorted(glob.glob(os.path.join(HERE, 'data', '*.npz'))):
            f.write(p, os.path.basename(p))
    print('wrote', z, f'{os.path.getsize(z) / 1e6:.0f} MB', zipfile.ZipFile(z).namelist())


if __name__ == '__main__':
    main()
