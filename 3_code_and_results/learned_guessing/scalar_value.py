"""Control player: learned one-step lookahead WITHOUT the HRM.

The value function is a small MLP on the ten summary numbers in exact_fast.SCALARS, trained on the same afterstates and
labels as the value head. If the HRM value head only matches this player, the gain comes from the lookahead and the
exact solver, not from what the HRM represents.

  python scalar_value.py fit  --data data                  -> data/scalar_value_weights.npz
  python scalar_value.py play --data data --games 4000 --start 0
"""
import argparse
import glob
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import exact_fast as E
import make_data as D

W, H, M = D.W, D.H, D.M


def value(w, sc):
    x = (sc - w['mu']) / w['sd']
    x = np.tanh(x @ w['a0'].T + w['b0'])
    x = np.tanh(x @ w['a1'].T + w['b1'])
    return 1 / (1 + np.exp(-(x @ w['a2'].T + w['b2'])[:, 0]))


def fit(path):
    import torch
    import torch.nn as nn
    torch.set_num_threads(4)
    torch.manual_seed(0)
    parts = [np.load(f) for f in sorted(glob.glob(f'{path}/train_*.npz'))]
    sc, y, game = (np.concatenate([p[k] for p in parts]) for k in ('sc', 'y', 'game'))
    hold = game % 20 == 0                                  # same held-out games as the value head
    mu, sd = sc[~hold].mean(0), sc[~hold].std(0) + 1e-6
    x, t = torch.from_numpy((sc - mu) / sd).float(), torch.from_numpy(y).float()
    xtr, ttr = x[~hold], t[~hold]
    net = nn.Sequential(nn.Linear(sc.shape[1], 48), nn.Tanh(), nn.Linear(48, 48), nn.Tanh(), nn.Linear(48, 1))
    steps, bs = 4000, 2048
    opt = torch.optim.AdamW(net.parameters(), 3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        i = torch.randint(len(xtr), (bs,))
        loss = nn.functional.binary_cross_entropy_with_logits(net(xtr[i]).squeeze(1), ttr[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    w = dict(mu=mu, sd=sd, **{f'{n}{j}': getattr(net[2 * j], a).detach().numpy().astype(np.float64)
                              for j in range(3) for n, a in (('a', 'weight'), ('b', 'bias'))})
    p, yt = value(w, sc[hold]), y[hold].astype(float)
    ll = lambda q: float(-np.mean(yt * np.log(q) + (1 - yt) * np.log(1 - q)))
    rank = np.empty(len(p))
    rank[np.argsort(p)] = np.arange(1, len(p) + 1)
    auc = (rank[yt > 0].sum() - yt.sum() * (yt.sum() + 1) / 2) / (yt.sum() * (1 - yt).sum())
    w.update(heldout_logloss=ll(p), heldout_auc=auc)
    np.savez(f'{path}/scalar_value_weights.npz', **w)
    print(f'{len(xtr)} positions; held-out log loss {ll(p):.4f} (constant {ll(np.full(len(p), y[~hold].mean())):.4f}), AUC {auc:.3f}')


def play(seed, w):
    nb = E.geometry(W, H)[0]
    mines = E.make_board(W, H, M, seed)
    nums, k = E.new_game(mines, W, H), 0
    while True:
        pos = E.advance(nums, mines, W, H, M)
        if pos is None:
            return 1, k
        k += 1
        cells = E.candidates(pos)
        kids = E.expand(pos, cells)
        v = value(w, np.array([E.scalars(x[3]) for x in kids]))
        v[[x[3].covered.bit_count() == M for x in kids]] = 1.0
        q = np.bincount([x[0] for x in kids], np.array([x[2] for x in kids]) * v, len(cells))
        if not E.open_cell(nums, mines, cells[int(q.argmax())], nb):
            return 0, k


def chunk(args):
    start, n, w = args
    return np.array([play(s, w) for s in range(start, start + n)], np.int16)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['fit', 'play'])
    ap.add_argument('--data', default='data')
    ap.add_argument('--games', type=int, default=4000)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    if a.what == 'fit':
        fit(a.data)
    else:
        t0, w = time.time(), dict(np.load(f'{a.data}/scalar_value_weights.npz'))
        base = D.SEED['test'] + a.start
        with ProcessPoolExecutor(a.workers) as ex:
            r = np.concatenate(list(ex.map(chunk, [(base + i, min(50, a.games - i), w) for i in range(0, a.games, 50)])))
        np.savez_compressed(f'{a.data}/scalar_players_{a.start:06d}.npz', seed=np.arange(base, base + a.games), won=r[:, 0], guesses=r[:, 1])
        print(f'{a.games} boards in {time.time() - t0:.0f}s: win {r[:, 0].mean():.4f}')
