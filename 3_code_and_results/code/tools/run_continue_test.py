"""Simulate both Kaggle sessions of notebooks/3_kaggle_hrm_continue_2_sessions.ipynb locally with tiny models."""
import json, os, shutil, subprocess, sys, zipfile
import matplotlib
from nbutil import write_embedded
matplotlib.use('Agg')

nb_path, base = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
script_src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'minesweeper_rm.py')  # code/
cells = [''.join(c['source']) for c in json.load(open(nb_path, encoding='utf-8'))['cells'] if c['cell_type'] == 'code']
shutil.rmtree(base, ignore_errors=True)
os.makedirs(base)

# "5-hour" stage: two tiny finished runs, zipped like results (2).zip and placed in a dataset folder
p1 = os.path.join(base, 'p1')
for name, d in (('hrm_large', '8'), ('hrm_medium', '6')):
    subprocess.run([sys.executable, script_src, 'train', '--arch', 'hrm', '--name', name, '--d', d, '--blocks', '1',
                    '--minutes', '0.05', '--eval_every', '0.02', '--eval_scale', '0.02', '--no_ttc', '--log_every', '1000',
                    '--out', p1], check=True, stdout=subprocess.DEVNULL)
os.makedirs(os.path.join(base, 'input1', 'minesweeper-hrm-5h'))
with zipfile.ZipFile(os.path.join(base, 'input1', 'minesweeper-hrm-5h', 'results (2).zip'), 'w') as z:
    for f in os.listdir(p1):
        z.write(os.path.join(p1, f), f)


def session(input_dir, work):
    os.makedirs(work)
    cwd = os.getcwd()
    os.chdir(work)
    os.environ['MS_INPUT'], os.environ['MS_UNZIP'] = input_dir, work + '_unzip'
    g = {'display': print}
    exec('\n'.join(l for l in cells[0].splitlines() if not l.startswith('!')), g)
    rest = write_embedded(cells)                              # the %%writefile cells
    exec(rest[0], g)
    launch = rest[1]
    for old, new in [('SESSION_TRAIN_HOURS = 8.25 ', 'SESSION_TRAIN_HOURS = 0.002 '),
                     ("'--eval_every', '60'", "'--eval_every', '0.04'"), ("'--eval_scale', '2'", "'--eval_scale', '0.02'"),
                     ("'--log_every', '500'", "'--log_every', '50'"), ('every=600', 'every=2')]:
        assert old in launch, old
        launch = launch.replace(old, new)
    exec(launch, g)
    exec(rest[2], g)
    os.chdir(cwd)


print('########## SESSION 1 (input: uploaded zip)')
session(os.path.join(base, 'input1'), os.path.join(base, 's1'))
print('########## SESSION 2 (input: session 1 notebook output)')
os.makedirs(os.path.join(base, 'input2'))
shutil.copytree(os.path.join(base, 's1'), os.path.join(base, 'input2', 'hrm-continue-s1'))
session(os.path.join(base, 'input2'), os.path.join(base, 's2'))
print('s2 files:', sorted(os.listdir(os.path.join(base, 's2'))))
print('s2 history:', sorted(os.listdir(os.path.join(base, 's2', 'history'))))
