"""CPU part of the learned-guessing experiment: training positions, and the exact (non-neural) players on the test boards.

  python make_data.py train --games 40000 --out data       -> data/train_*.npz
  python make_data.py exact --games 16000 --out data       -> data/exact_players.npz

Seeds never overlap: training boards start at 10,000,000, validation at 20,000,000, test at 30,000,000.

Training targets. At a guess the player opens cell c and sees a number n; call the position right after that (before any
cascade) the afterstate. V(afterstate) = P(win from here if the exact greedy player finishes the game). Every game is
first played greedily. Then `branches` times, one of its guesses is replaced by a random candidate cell and greedy play
finishes the game from there, so V also sees clicks greedy would not make. Labels are the real outcomes of those
continuations. The hidden board is used only to answer clicks, never to choose them, so it is a fair sample of the
layouts consistent with what the player sees.
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import exact_fast as E

W, H, M = 30, 16, 99
SEED = dict(train=10_000_000, val=20_000_000, test=30_000_000)


def finish(nums, mines, rng, after, stuck=None):
    """Greedy play to the end from `nums`. Appends afterstates (and the positions where it had to guess)."""
    nb = E.geometry(W, H)[0]
    while True:
        pos = E.advance(nums, mines, W, H, M)
        if pos is None:
            return 1
        c = E.greedy(pos, rng)
        if stuck is not None:
            stuck.append((list(nums), pos, c))
        if mines[c]:
            return 0
        record(nums, mines, pos, c, after)
        E.open_cell(nums, mines, c, nb)


def record(nums, mines, pos, c, after):
    n = sum(mines[j] for j in E.geometry(W, H)[0][c])
    ch = pos.child(c, n)
    after.append((np.array(E.child_nums(nums, c, n), np.int8), np.frombuffer(E.quantise(ch.probs), np.uint8),
                  np.array(E.scalars(ch), np.float32)))


def train_game(seed, branches):
    nb = E.geometry(W, H)[0]
    rng = np.random.default_rng([seed, 1])
    mines = E.make_board(W, H, M, seed)
    stuck, after = [], []
    y = finish(E.new_game(mines, W, H), mines, rng, after, stuck)
    out = [(a, y) for a in after]
    for _ in range(branches if stuck else 0):
        nums, pos, c0 = stuck[int(rng.integers(len(stuck)))]
        cells = [c for c in E.candidates(pos) if c != c0]
        if not cells:
            continue
        c = cells[int(rng.integers(len(cells)))]
        if mines[c]:
            continue
        nums, after = list(nums), []
        record(nums, mines, pos, c, after)
        E.open_cell(nums, mines, c, nb)
        y = finish(nums, mines, rng, after)
        out += [(a, y) for a in after]
    st = [(np.array(n, np.int8), np.frombuffer(E.quantise(p.probs), np.uint8)) for n, p, _ in stuck]
    return out, st, np.packbits(np.frombuffer(mines, np.uint8))


def train_chunk(args):
    start, n, branches = args
    A, S = [], []
    for seed in range(start, start + n):
        out, st, mines = train_game(seed, branches)
        A += [(*a, y, seed) for a, y in out]
        S += [(*s, mines, seed) for s in st]
    f = lambda rows, j, dt: np.stack([np.asarray(r[j], dt) for r in rows])
    return dict(nums=f(A, 0, np.int8), pq=f(A, 1, np.uint8), sc=f(A, 2, np.float32), y=f(A, 3, np.uint8), game=f(A, 4, np.int64),
                s_nums=f(S, 0, np.int8), s_pq=f(S, 1, np.uint8), s_mines=f(S, 2, np.uint8), s_game=f(S, 3, np.int64))


def two_step(pos, cells, kids):
    """Classical lookahead without learning: P(survive this click and the next one)."""
    q = [0.0] * len(cells)
    for a, _, p, ch in kids:
        pr = [x for x in ch.probs if x >= 0]
        q[a] += p * (1 - min(pr))
    return q


def play_exact(seed, player):
    """Returns (won, number of guesses)."""
    nb = E.geometry(W, H)[0]
    rng = np.random.default_rng([seed, 2])
    mines = E.make_board(W, H, M, seed)
    nums, k = E.new_game(mines, W, H), 0
    while True:
        pos = E.advance(nums, mines, W, H, M)
        if pos is None:
            return 1, k
        k += 1
        if player == 'greedy':
            c = E.greedy(pos, rng)
        elif player == 'corner':
            c = E.greedy_corner(pos)
        else:
            cells = E.candidates(pos)
            q = two_step(pos, cells, E.expand(pos, cells))
            c = cells[int(np.argmax(q))]
        if not E.open_cell(nums, mines, c, nb):
            return 0, k


def exact_chunk(args):
    start, n = args
    return np.array([[play_exact(s, p) for p in ('greedy', 'corner', 'two_step')] for s in range(start, start + n)], np.int16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['train', 'exact'])
    ap.add_argument('--games', type=int, default=40000)
    ap.add_argument('--start', type=int, default=0, help='skip this many games (lets a run be split into parts)')
    ap.add_argument('--branches', type=int, default=2)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--chunk', type=int, default=100)
    ap.add_argument('--out', default='data')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    base = SEED['train' if a.what == 'train' else 'test'] + a.start
    starts = [(base + i, min(a.chunk, a.games - i)) for i in range(0, a.games, a.chunk)]
    with ProcessPoolExecutor(a.workers) as ex:
        if a.what == 'exact':
            r = np.concatenate(list(ex.map(exact_chunk, starts)))
            np.savez_compressed(f'{a.out}/exact_players_{a.start:06d}.npz', seed=np.arange(base, base + a.games), won=r[:, :, 0],
                                guesses=r[:, :, 1], players=['greedy', 'corner', 'two_step'])
            print(f'{a.games} boards in {time.time() - t0:.0f}s; win rates', dict(zip(['greedy', 'corner', 'two_step'],
                                                                                        r[:, :, 0].mean(0).round(4).tolist())))
        else:
            parts = list(ex.map(train_chunk, [(s, n, a.branches) for s, n in starts]))
            d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            np.savez_compressed(f'{a.out}/train_{a.start:06d}.npz', **d)
            print(f"{a.games} games in {time.time() - t0:.0f}s: {len(d['y'])} afterstates (mean label {d['y'].mean():.3f}), "
                  f"{len(d['s_nums'])} guess positions")


if __name__ == '__main__':
    main()
