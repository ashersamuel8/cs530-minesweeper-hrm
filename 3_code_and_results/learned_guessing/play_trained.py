"""Play expert Minesweeper with the trained heads. Nothing is trained here.

  python play_trained.py --setup value     --games 100      HRM + value head + one-step lookahead
  python play_trained.py --setup outcome   --games 100      HRM + outcome head
  python play_trained.py --setup hrm_alone --games 100      HRM alone

The boards are the first --games test boards of the Kaggle run, so the script also reports how many games end the same
way as they did there. A few may differ: the GPU run used 16-bit arithmetic, which can flip a close call.
"""
import argparse
import json
import multiprocessing as mp
import os

import numpy as np
import torch

import learned_guessing as L

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, '..', 'checkpoints', 'hrm_medium_onpolicy_5.7M_4090_7.3h.pt')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--setup', required=True, choices=['value', 'outcome', 'hrm_alone'])
    ap.add_argument('--games', type=int, default=100)
    ap.add_argument('--ckpt', default=CKPT, help='the medium HRM checkpoint (not in git)')
    ap.add_argument('--heads', default=os.path.join(HERE, 'results', 'heads.pt'))
    ap.add_argument('--workers', type=int, default=4, help='CPU processes for the exact solver')
    ap.add_argument('--device', help='e.g. cpu (default: every GPU, or the CPU if there is none)')
    a = ap.parse_args()
    if not os.path.exists(a.ckpt):
        ap.error(f'no checkpoint at {os.path.normpath(a.ckpt)}: pass --ckpt')
    R = json.load(open(os.path.join(HERE, 'results', 'results.json')))
    devs = [a.device] if a.device else [f'cuda:{i}' for i in range(torch.cuda.device_count())] or ['cpu']
    gpu = devs[0] != 'cpu'
    seeds = np.arange(L.D.SEED['test'], L.D.SEED['test'] + a.games)
    nets = L.Nets(a.ckpt, devs)
    if a.setup == 'hrm_alone':
        won = L.hrm_alone(nets.back[0], seeds, 256)
    else:
        head = {'value': L.ValueHead, 'outcome': L.OutcomeHead}[a.setup](nets.back[0].d)
        head.load_state_dict(torch.load(a.heads, map_location='cpu', weights_only=True)[a.setup])
        nets.spread(a.setup, head)
        with mp.get_context('spawn').Pool(a.workers) as pool:
            _, r = L.play_many(nets, pool, seeds, a.setup, 1e9, 256 if gpu else 10, 512 if gpu else 64,
                               R['players']['outcome']['lam'])
        won = r[:, 0]
    lo, hi = L.rm.wilson(int(won.sum()), len(won))
    print(f'{a.setup}: won {int(won.sum())} of {len(won)} = {100 * won.mean():.1f}% (95% CI {100 * lo:.1f} to {100 * hi:.1f})')
    ref = np.array([int(c) for c in R['per_board'][a.setup]['won'][:len(won)]])
    if len(ref):
        same = int((won[:len(ref)] == ref).sum())
        print(f'same result as the Kaggle run on {same} of {len(ref)} boards (it won {int(ref.sum())} of them)')


if __name__ == '__main__':
    main()
