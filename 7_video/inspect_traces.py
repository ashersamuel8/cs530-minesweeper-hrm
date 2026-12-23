"""Print one recorded game move by move, with the exact risk at small endgames (check for the captions)."""
import itertools, os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))


def exact(before, counts, M, limit=22):
    H, W = before.shape
    cov = [tuple(c) for c in np.argwhere(~before)]
    front = [c for c in cov if any(before[y, x] for y in range(max(0, c[0]-1), min(H, c[0]+2)) for x in range(max(0, c[1]-1), min(W, c[1]+2)))]
    inner = len(cov) - len(front)
    ix = {c: i for i, c in enumerate(front)}
    cons = []
    for y, x in np.argwhere(before):
        n = [ix[(j, i)] for j in range(max(0, y-1), min(H, y+2)) for i in range(max(0, x-1), min(W, x+2)) if (j, i) in ix]
        if n: cons.append((n, int(counts[y, x])))
    from math import comb
    sols = []
    val = [None] * len(front)
    by = [[] for _ in front]
    for n, c in cons:
        for i in n: by[i].append((n, c))
    def ok(i):
        for n, c in by[i]:
            s = sum(val[j] or 0 for j in n); u = sum(val[j] is None for j in n)
            if s > c or s + u < c: return False
        return True
    def rec(i):
        if len(sols) > 300000: raise OverflowError
        if i == len(front):
            k = M - sum(val)
            if 0 <= k <= inner: sols.append((tuple(val), comb(inner, k)))
            return
        for v in (0, 1):
            val[i] = v
            if ok(i): rec(i + 1)
            val[i] = None
    rec(0)
    tot = sum(w for _, w in sols)
    p = {c: sum(w for s, w in sols if s[ix[c]]) / tot for c in front}
    if inner:
        pi = sum(w * (M - sum(s)) / inner for s, w in sols) / tot
        p.update({c: pi for c in cov if c not in ix})
    return p, len(sols)


if __name__ == '__main__':
    sys.setrecursionlimit(5000)
    name, g = sys.argv[1], int(sys.argv[2])
    D = pickle.load(open(os.path.join(HERE, 'traces', name + '.pkl'), 'rb'))
    G = D['games'][g]; M = int(G['mines'].sum())
    for k, m in enumerate(G['moves']):
        pr = m['steps'][-1]; c = np.argwhere(m['click'])
        s = f"{k:2d} {'GUESS' if m['guess'] else 'sure '} n={len(c):3d} opened {int(m['before'].sum())}->{int(m['after'].sum())} risk={pr[m['click']].min():.3f} covered={int((~m['before']).sum())} hit={m['hit']}"
        if m['guess']:
            s += f" at={c[0].tolist()} passes={[round(float(q[tuple(c[0])]),3) for q in m['steps']]}"
            if (~m['before']).sum() < 140:
                try:
                    p, n = exact(m['before'], G['counts'], M)
                    s += f" | exact here={p[tuple(c[0])]:.3f} min={min(p.values()):.3f} layouts={n}"
                except OverflowError: s += ' | exact: too many'
        print(s)
