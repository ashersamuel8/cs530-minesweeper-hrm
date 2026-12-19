"""Checks of exact_fast.py against independent references. Run: python test_exact_fast.py [path to probbench folder]

1. brute force over every layout on small boards (layout counts and probabilities);
2. the lookahead identity: summing "cell is safe and shows n" over n gives P(safe), and each child solved incrementally
   equals the same position solved from scratch;
3. optional: agreement with probbench, a separate exact solver that is not in this repo, on real expert positions.
"""
import itertools
import sys

import numpy as np

import exact_fast as E


def stuck_and_other_positions(W, H, M, games, seed):
    rng = np.random.default_rng(seed)
    nb = E.geometry(W, H)[0]
    for g in range(games):
        mines = E.make_board(W, H, M, seed * 100003 + g)
        nums = E.new_game(mines, W, H)
        while sum(v < 0 for v in nums) > M:
            yield list(nums)
            pos = E.solve(nums, W, H, M)
            c = next(E.bits(pos.safe)) if pos.safe and rng.random() < .7 else E.greedy(pos, rng)
            if not E.open_cell(nums, mines, c, nb):
                break


def test_brute_force():
    n = 0
    for W, H, M in [(4, 4, 3), (5, 4, 4), (5, 4, 7), (6, 3, 5)]:
        nb = E.geometry(W, H)[0]
        for nums in stuck_and_other_positions(W, H, M, 25, 1):
            cov = [i for i, v in enumerate(nums) if v < 0]
            tot, hits = 0, np.zeros(W * H)
            for combo in itertools.combinations(cov, M):
                s = set(combo)
                if all(v < 0 or sum(j in s for j in nb[i]) == v for i, v in enumerate(nums)):
                    tot += 1
                    hits[list(combo)] += 1
            pos = E.solve(nums, W, H, M)
            assert pos.total == tot
            assert all(abs(pos.probs[i] - hits[i] / tot) < 1e-12 for i in cov)
            n += 1
    print(f'brute force: {n} positions agree exactly')


def test_children(W=30, H=16, M=99, games=12):
    n = 0
    for nums in stuck_and_other_positions(W, H, M, games, 2):
        pos = E.solve(nums, W, H, M)
        if pos.safe:
            continue
        cells = E.candidates(pos)
        mass = [0.0] * len(cells)
        for a, v, p, ch in E.expand(pos, cells):
            mass[a] += p
            ref = E.solve(E.child_nums(nums, cells[a], v), W, H, M)
            assert ref.total == ch.total and max(abs(x - y) for x, y in zip(ref.probs, ch.probs)) < 1e-12
            assert (ref.safe & ref.covered) == (ch.safe & ch.covered)
            n += 1
        for a, c in enumerate(cells):
            assert abs(mass[a] - (1 - pos.probs[c])) < 1e-12
    print(f'lookahead: {n} child positions equal a from-scratch solve; outcome probabilities sum to P(safe)')


def test_probbench(path, games=25):
    sys.path.insert(0, path)
    from probbench import exact
    from probbench.board import State
    n = 0
    for W, H, M in [(30, 16, 99), (16, 16, 40), (9, 9, 10)]:
        for nums in stuck_and_other_positions(W, H, M, games, 3):
            a = np.array(nums, dtype=np.int8).reshape(H, W)
            ref = exact.solve(State(H, W, M, a >= 0, a))
            pos = E.solve(nums, W, H, M)
            assert ref.total == pos.total
            p = np.array(pos.probs).reshape(H, W)
            assert np.nanmax(np.abs(np.where(a >= 0, np.nan, p) - ref.probs)) < 1e-12
            n += 1
    print(f'probbench: {n} positions agree (same layout counts, probabilities within 1e-12)')


if __name__ == '__main__':
    test_brute_force()
    test_children()
    if len(sys.argv) > 1:
        test_probbench(sys.argv[1])
