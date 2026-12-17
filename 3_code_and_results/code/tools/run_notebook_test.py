"""Execute a Kaggle notebook's (e.g. notebooks/1_kaggle_hrm_vs_trm_30min.ipynb) code cells the way Kaggle would, with a tiny budget, in an empty folder."""
import json, os, sys
import matplotlib
from nbutil import write_embedded
matplotlib.use('Agg')

nb_path, work = os.path.abspath(sys.argv[1]), sys.argv[2]
os.makedirs(work, exist_ok=True)
os.chdir(work)
cells = [''.join(c['source']) for c in json.load(open(nb_path, encoding='utf-8'))['cells'] if c['cell_type'] == 'code']
g = {'display': print}
exec('\n'.join(l for l in cells[0].splitlines() if not l.startswith('!')), g)          # skip !nvidia-smi
rest = write_embedded(cells)                                                       # the %%writefile cells
launch = (rest[0].replace('TRAIN_MINUTES = 30 ', 'TRAIN_MINUTES = 0.1 ')
          .replace("EXTRA = {'hrm': [], 'trm': []}",
                   "EXTRA = {a: ['--d', '8', '--blocks', '1', '--eval_every', '0.04', '--eval_scale', '0.03'] for a in ('hrm', 'trm')}")
          .replace('every=60', 'every=2'))
assert 'TRAIN_MINUTES = 0.1' in launch and "'--d', '8'" in launch
exec(launch, g)
exec(rest[1], g)
print('files:', sorted(os.listdir('.')))
