"""Exact Minesweeper engine used by the learned-guessing experiment (pure Python, no dependencies beyond NumPy).

Same mathematics as probbench/exact.py (uniform posterior over layouts with exactly M mines), rewritten so that the
one-step lookahead is cheap: cells are bits of a Python int, and a child position "cell c shows number n" is solved from
its parent's already-propagated clues, re-using every connected component the click did not touch.

Board = flat list `nums` of length W*H: -1 covered, 0..8 the revealed number. Rule: the first click (cell 0) is safe.
"""
from functools import lru_cache
from math import comb

import numpy as np


class Inconsistent(Exception):
    pass


@lru_cache(None)
def geometry(W, H):
    nb = []
    for i in range(W * H):
        r, c = divmod(i, W)
        nb.append(tuple(a * W + b for a in range(max(0, r - 1), min(H, r + 2))
                        for b in range(max(0, c - 1), min(W, c + 2)) if (a, b) != (r, c)))
    return tuple(nb), tuple(sum(1 << j for j in v) for v in nb)


def bits(m):
    while m:
        low = m & -m
        yield low.bit_length() - 1
        m ^= low


# ---------------------------------------------------------------------------------------------- propagation
def _propagate(clues, safe, mine):
    """clues: {mask: need}. Unit rules + subset reasoning; returns reduced clues, all-safe mask, all-mine mask."""
    while True:
        new_safe = new_mine = 0
        out = {}
        for m, n in clues.items():                        # substitute known cells
            if m & mine:
                n -= (m & mine).bit_count()
                m &= ~mine
            m &= ~safe
            k = m.bit_count()
            if n < 0 or n > k:
                raise Inconsistent
            if not m:
                continue
            if n == 0:
                new_safe |= m
            elif n == k:
                new_mine |= m
            elif out.setdefault(m, n) != n:
                raise Inconsistent
        if new_safe & new_mine:
            raise Inconsistent
        if not (new_safe or new_mine):
            items = list(out.items())                     # subset reasoning
            for a, na in items:
                for b, nb in items:
                    if a != b and a & b == a:
                        d, dn = b & ~a, nb - na
                        k = d.bit_count()
                        if dn < 0 or dn > k:
                            raise Inconsistent
                        if dn == 0:
                            new_safe |= d
                        elif dn == k:
                            new_mine |= d
            if new_safe & new_mine:
                raise Inconsistent
            if not (new_safe or new_mine):
                return out, safe, mine
        safe |= new_safe
        mine |= new_mine
        clues = out


# ---------------------------------------------------------------------------------------------- one component
def _solve_component(clues):
    """clues: tuple of (mask, need), connected. Returns boxes, sizes, N[k] = #layouts with k mines, T[k][b] = mines in
    box b summed over those layouts. Dynamic programme over boxes; state = remaining need of the open clues."""
    masks = [m for m, _ in clues]
    union = 0
    for m in masks:
        union |= m
    boxes = [union]
    for m in masks:                                       # cells with identical clue membership form one box
        nxt = []
        for b in boxes:
            x = b & m
            if x:
                nxt.append(x)
            if b ^ x:
                nxt.append(b ^ x)
        boxes = nxt
    nc = len(masks)
    adj = [{j for j in range(nc) if masks[i] & masks[j]} for i in range(nc)]
    start = min(range(nc), key=lambda c: len(adj[c]))     # breadth-first clue order keeps the open set small
    seen, q = {start}, [start]
    for c in q:
        for d in sorted(adj[c] - seen, key=lambda d: len(adj[d])):
            seen.add(d)
            q.append(d)
    order, left = [], list(boxes)
    for c in q:
        take = [b for b in left if b & masks[c]]
        take.sort(key=lambda b: sum(1 for m in masks if m & b))
        order += take
        left = [b for b in left if not b & masks[c]]
    boxes = order
    sizes = [b.bit_count() for b in boxes]
    member = [[c for c in range(nc) if masks[c] & b] for b in boxes]
    last = [max(i for i, cl in enumerate(member) if c in cl) for c in range(nc)]
    room = [m.bit_count() for m in masks]                 # unassigned cells of each clue
    states = {tuple(n for _, n in clues): {0: (1, ())}}
    for i, (s, cl) in enumerate(zip(sizes, member)):
        for c in cl:
            room[c] -= s
        new = {}
        for key, byk in states.items():
            lo, hi = 0, s
            for c in cl:
                hi = min(hi, key[c])
                lo = max(lo, key[c] - room[c])
            for m in range(lo, hi + 1):
                k2 = list(key)
                for c in cl:
                    k2[c] -= m
                w = comb(s, m)
                tgt = new.setdefault(tuple(k2), {})
                for k, (cnt, tal) in byk.items():
                    cw = cnt * w
                    e = tgt.get(k + m)
                    if e is None:
                        tgt[k + m] = (cw, tuple([t * w for t in tal]) + (m * cw,))
                    else:
                        tgt[k + m] = (e[0] + cw, tuple([x + t * w for x, t in zip(e[1], tal)]) + (e[1][-1] + m * cw,))
        states = new
    final = states.get((0,) * nc)
    if not final:
        raise Inconsistent
    kmax = max(final)
    N = [final[k][0] if k in final else 0 for k in range(kmax + 1)]
    T = [final[k][1] if k in final else (0,) * len(boxes) for k in range(kmax + 1)]
    return boxes, sizes, N, T


def _components(clues):
    left = sorted(clues.items())
    out = []
    while left:
        m, n = left.pop()
        group, union, grew = [(m, n)], m, True
        while grew:
            grew, rest = False, []
            for it in left:
                if it[0] & union:
                    group.append(it)
                    union |= it[0]
                    grew = True
                else:
                    rest.append(it)
            left = rest
        out.append(tuple(sorted(group)))
    return out


def _conv(a, b):
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                out[i + j] += x * y
    return out


# ---------------------------------------------------------------------------------------------- whole position
class Position:
    """Exact solution of one observable position. total = number of consistent layouts; probs[i] = P(mine), -1 = open."""
    __slots__ = ('W', 'H', 'M', 'covered', 'clues', 'safe', 'mine', 'total', 'probs', 'cache')

    def __init__(s, W, H, M, covered, clues, safe, mine, cache):
        s.W, s.H, s.M, s.covered, s.cache = W, H, M, covered, cache
        clues, safe, mine = _propagate(clues, safe, mine)
        s.clues, s.safe, s.mine = clues, safe, mine
        sols = []
        unknown = covered & ~safe & ~mine
        for comp in _components(clues):
            sol = cache.get(comp)
            if sol is None:
                try:
                    sol = _solve_component(comp)
                except Inconsistent:
                    sol = False
                cache[comp] = sol
            if sol is False:
                raise Inconsistent
            sols.append(sol)
            for b in sol[0]:
                unknown &= ~b
        left, n_int = M - mine.bit_count(), unknown.bit_count()
        pre = [[1]]
        for sol in sols:
            pre.append(_conv(pre[-1], sol[2]))
        ways = [comb(n_int, left - k) if 0 <= left - k else 0 for k in range(len(pre[-1]) + 1)]
        Z = sum(g * ways[k] for k, g in enumerate(pre[-1]))
        if Z == 0:
            raise Inconsistent
        s.total = Z
        pr = [-1.0] * (W * H)
        for i in bits(covered & safe):
            pr[i] = 0.0
        for i in bits(covered & mine):
            pr[i] = 1.0
        suf = [1]
        for ci in range(len(sols) - 1, -1, -1):           # leave-one-out convolutions give every box's numerator
            boxes, sizes, N, T = sols[ci]
            rest = _conv(pre[ci], suf)
            h = [sum(g * ways[k + j] for j, g in enumerate(rest)) for k in range(len(N))]
            for b, (mask, size) in enumerate(zip(boxes, sizes)):
                p = sum(T[k][b] * h[k] for k in range(len(N))) / (Z * size)
                for i in bits(mask):
                    pr[i] = p
            suf = _conv(N, suf)
        if n_int:
            exp = sum(g * ways[k] * (left - k) for k, g in enumerate(pre[-1]))
            p = exp / (Z * n_int)
            for i in bits(unknown):
                pr[i] = p
        s.probs = pr

    def child(s, c, n):
        """The position after cell c is opened and shows n, before any cascade. None if impossible."""
        bit = 1 << c
        nbm = geometry(s.W, s.H)[1][c] & s.covered
        clues = dict(s.clues)
        need = n - (nbm & s.mine).bit_count()
        free = nbm & ~s.mine & ~s.safe
        if need < 0 or need > free.bit_count():
            return None
        if free:
            if clues.setdefault(free, need) != need:
                return None
        try:
            # c itself may sit in old clues: _propagate removes it because it is now known safe
            return Position(s.W, s.H, s.M, s.covered & ~bit, clues, s.safe | bit, s.mine, s.cache)
        except Inconsistent:
            return None


def solve(nums, W, H, M, cache=None):
    nbm = geometry(W, H)[1]
    covered = 0
    for i, v in enumerate(nums):
        if v < 0:
            covered |= 1 << i
    clues = {}
    for i, v in enumerate(nums):
        if v >= 0:
            m = nbm[i] & covered
            if m:
                if clues.setdefault(m, v) != v:
                    raise Inconsistent
            elif v and not m:
                raise Inconsistent
    return Position(W, H, M, covered, clues, 0, 0, {} if cache is None else cache)


# ---------------------------------------------------------------------------------------------- games
def make_board(W, H, M, seed):
    """Hidden layout (bytes of 0/1). Cell 0 is never a mine."""
    idx = np.random.default_rng(seed).choice(W * H - 1, size=M, replace=False) + 1
    b = np.zeros(W * H, dtype=np.uint8)
    b[idx] = 1
    return b.tobytes()


def open_cell(nums, mines, c, nb):
    """Open c with the usual cascade, in place. False if it was a mine."""
    if mines[c]:
        return False
    stack = [c]
    while stack:
        i = stack.pop()
        if nums[i] < 0:
            nums[i] = n = sum([mines[j] for j in nb[i]])
            if n == 0:
                stack += [j for j in nb[i] if nums[j] < 0]
    return True


def new_game(mines, W, H):
    nums = [-1] * (W * H)
    open_cell(nums, mines, 0, geometry(W, H)[0])
    return nums


def advance(nums, mines, W, H, M):
    """Open every provably safe cell until the game is won (returns None) or a guess is needed (returns the Position)."""
    nb = geometry(W, H)[0]
    while True:
        if sum(1 for v in nums if v < 0) == M:
            return None
        pos = solve(nums, W, H, M)
        if not pos.safe:
            return pos
        for i in bits(pos.safe):
            open_cell(nums, mines, i, nb)


def candidates(pos, k=8):
    """Up to k cells worth considering, by exact risk only. Interior cells all share one risk, so they are represented
    by at most four structurally different ones (fewest neighbours: corner / edge / middle; and next to the frontier)."""
    W, H, pr = pos.W, pos.H, pos.probs
    nb = geometry(W, H)[0]
    front = 0
    for m in pos.clues:
        front |= m
    unknown = pos.covered & ~pos.mine
    cells, inner = list(bits(unknown & front)), list(bits(unknown & ~front))
    reps = {}
    for i in inner:
        reps.setdefault(len(nb[i]), i)
    for i in inner:
        if any(not pos.covered >> j & 1 or front >> j & 1 for j in nb[i]):
            reps['near'] = i
            break
    cells += sorted(set(reps.values()))
    cells.sort(key=lambda i: (pr[i], i))
    return cells[:k]


def greedy(pos, rng):
    """The exact-probability guesser: lowest mine probability, ties broken at random."""
    pr = pos.probs
    best = min(p for p in pr if p >= 0)
    ties = [i for i, p in enumerate(pr) if 0 <= p <= best + 1e-12]
    return ties[int(rng.integers(len(ties)))]


def greedy_corner(pos, rng=None):
    """Same, but ties go to the cell with the fewest neighbours (the usual corner-then-edge trick)."""
    nb = geometry(pos.W, pos.H)[0]
    pr = pos.probs
    best = min(p for p in pr if p >= 0)
    return min((i for i, p in enumerate(pr) if 0 <= p <= best + 1e-12), key=lambda i: (len(nb[i]), i))


def expand(pos, cells):
    """One-step lookahead: [(cell index in `cells`, n, P(cell is safe and shows n), child Position)]. Exact."""
    out = []
    nb = geometry(pos.W, pos.H)[0]
    for a, c in enumerate(cells):
        for n in range(len(nb[c]) + 1):
            ch = pos.child(c, n)
            if ch is not None:
                out.append((a, n, ch.total / pos.total, ch))
    return out


def child_nums(nums, c, n):
    v = list(nums)
    v[c] = n
    return v


# ---------------------------------------------------------------------------------------------- features for the heads
def quantise(pr):
    """P(mine) as one byte: 0 = provably safe, 255 = provably a mine (or already open), else 1..254."""
    return bytes([255 if p < 0 or p >= 1.0 else 0 if p <= 0.0 else 1 + int(p * 253 + 0.5) for p in pr])


SCALARS = ['covered/480', 'mines left/50', 'provably safe/10', 'no safe cell', 'best risk if stuck', 'undecided/50',
           'expected coin flips/10', 'density of the rest', 'components/10', 'won']


def scalars(pos):
    """Ten summary numbers of a position, all read off the exact solution."""
    pr = [p for p in pos.probs if p >= 0]
    und = [p for p in pr if 0 < p < 1]
    ns, nm = pos.safe & pos.covered, pos.mine & pos.covered
    left = pos.M - nm.bit_count()
    won = len(pr) == pos.M
    stuck = not ns and not won
    return [len(pr) / 480, left / 50, min(ns.bit_count(), 30) / 10, float(stuck), min(und) if stuck and und else 0.0,
            len(und) / 50, sum(min(p, 1 - p) for p in und) / 10, left / max(len(und), 1), len(_components(pos.clues)) / 10,
            float(won)]
