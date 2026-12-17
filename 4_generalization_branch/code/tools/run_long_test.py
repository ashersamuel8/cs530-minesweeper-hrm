"""Execute kaggle_hrm_long.ipynb's code cells the way Kaggle would, with a tiny budget, in an empty folder."""
import json, os, sys
import matplotlib
matplotlib.use('Agg')

nb_path, work = os.path.abspath(sys.argv[1]), sys.argv[2]
os.makedirs(work, exist_ok=True)
os.chdir(work)
cells = [''.join(c['source']) for c in json.load(open(nb_path, encoding='utf-8'))['cells'] if c['cell_type'] == 'code']
g = {'display': print}
exec('\n'.join(l for l in cells[0].splitlines() if not l.startswith('!')), g)
head, body = cells[1].split('\n', 1)
assert head == '%%writefile minesweeper_rm.py'
open('minesweeper_rm.py', 'w', encoding='utf-8').write(body)
reps = [('TRAIN_MINUTES = 300 ', 'TRAIN_MINUTES = 0.12 '), ("'--d', '384'", "'--d', '8'"), ("'--d', '192'", "'--d', '6'"),
        ("'--eval_every', '30'", "'--eval_every', '0.05'"), ("'--eval_scale', '2'", "'--eval_scale', '0.03', '--ttc_scale', '0.02'"),
        ("'--log_every', '200'", "'--log_every', '20'"), ('every=300', 'every=2')]
launch = cells[2]
for old, new in reps:
    assert old in launch, old
    launch = launch.replace(old, new)
exec(launch, g)
exec(cells[3], g)
print('files:', sorted(os.listdir('.')))
