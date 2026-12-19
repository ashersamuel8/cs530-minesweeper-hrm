#!/usr/bin/env python
"""Learned guessing on the frozen medium HRM, against the exact-probability guesser on identical expert boards.

Every player opens all provably safe cells (exact solver). They differ only when a guess is needed:

  greedy      lowest exact P(mine), random ties                                   <- the baseline
  corner      same, ties to the cell with the fewest neighbours                   (classical)
  two_step    maximise P(survive this click and the next one)                     (classical lookahead, no learning)
  scalar_value  the same lookahead as `value`, but V is a tiny MLP on ten exact-solver numbers: learned, no HRM (control)
  outcome     outcome head: log P(safe) + lambda * entropy of the number the cell would show
  value       value head + one-step lookahead: sum over n of P(safe and shows n) * V(position after seeing n)
  hrm_alone   the frozen medium HRM with its own policy and no solver             (reference)

The HRM is never updated: only the two small heads are trained, on its final high-level state zH. The classical players
are read from exact_players_*.npz (made by make_data.py); a few boards are replayed here to check they match.

  python learned_guessing.py --data DIR --ckpt hrm_medium.pt --out results
"""
import argparse
import glob
import json
import math
import multiprocessing as mp
import os
import sys
import threading
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import exact_fast as E
import make_data as D

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))   # on Kaggle: same folder
import minesweeper_rm as rm                                # noqa: E402

W, H, M = D.W, D.H, D.M
NB = E.geometry(W, H)[0]
T0 = time.time()


def log(msg):
    print(f'[{(time.time() - T0) / 60:5.1f}m] {msg}', flush=True)


# ============================================================================ frozen backbone + heads
def encode(nums):
    """int8 boards (B, 480), -1 = covered -> the 12 input planes the HRM was trained on."""
    v = nums.view(-1, H, W).long()
    return rm.encode(v >= 0, v.clamp(min=0), M)


class Backbone:
    """The frozen medium HRM on one device. Every position starts from the initial latent state."""

    def __init__(s, ckpt, dev):
        ck = torch.load(ckpt, map_location='cpu', weights_only=True)
        s.dev, s.S, s.thr, s.d = dev, ck['S'], ck['thr'], ck['cfg']['d']
        s.amp = dev.startswith('cuda')
        s.net = rm.build(ck['cfg'])
        s.net.load_state_dict({k: v.float() for k, v in ck[ck.get('use', 'ema')].items()})
        s.net = s.net.to(dev).eval().requires_grad_(False)
        if s.amp:
            s.net = s.net.to(memory_format=torch.channels_last)
        s.meta = ck['meta']

    @torch.no_grad()
    def features(s, nums):
        x = encode(nums)
        st = s.net.init_state(len(x), H, W)
        with rm.autocast(s.amp):
            for _ in range(s.S):
                st, _ = s.net.segment(st, x)
        return st[0].float()                              # zH


def planes(nums, pq):
    """What the exact solver knows, as 4 planes: P(mine), provably safe, provably a mine, covered."""
    cov = (nums < 0).view(-1, 1, H, W).float()
    q = pq.view(-1, 1, H, W).float()
    p = ((q - 1) / 253).clamp(0, 1)
    return torch.cat([p * cov, (q == 0) * cov, (q == 255) * cov, cov], 1)


class ValueHead(nn.Module):
    """P(win) of a position. Small conv net on (zH, exact-solver planes), pooled, plus ten exact summary numbers."""

    def __init__(s, d, h=96):
        super().__init__()
        s.inp = nn.Conv2d(d + 4, h, 1)
        s.c = nn.ModuleList([nn.Conv2d(h, h, 3, padding=1) for _ in range(3)])
        s.n = nn.ModuleList([nn.GroupNorm(8, h) for _ in range(3)])
        s.out = nn.Sequential(nn.Linear(3 * h + len(E.SCALARS), 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1))

    def forward(s, z, pl, sc):
        x = s.inp(torch.cat([z, pl], 1))
        for c, n in zip(s.c, s.n):
            x = x + c(F.gelu(n(x)))
        und = pl[:, 3:] * (1 - pl[:, 1:2]) * (1 - pl[:, 2:3])        # covered and undecided
        mean = (x * und).sum((2, 3)) / und.sum((2, 3)).clamp(min=1)
        mx = (x - 1e4 * (1 - und)).amax((2, 3)).clamp(min=-50)
        return s.out(torch.cat([mean, mx, x.mean((2, 3)), sc], 1)).squeeze(1)


class OutcomeHead(nn.Module):
    """Per covered cell: mine, or the number 0..8 it would show (class 9 = mine)."""

    def __init__(s, d, h=192):
        super().__init__()
        s.f = nn.Sequential(nn.Conv2d(d + 4, h, 1), nn.GELU(), nn.Conv2d(h, h, 3, padding=1), nn.GELU(), nn.Conv2d(h, 10, 1))

    def forward(s, z, pl):
        return s.f(torch.cat([z, pl], 1))


class Nets:
    """One frozen backbone per device, heads trained on the first device and copied to the others."""

    def __init__(s, ckpt, devs):
        s.devs = devs
        s.back = [Backbone(ckpt, d) for d in devs]
        s.value, s.outcome = [None] * len(devs), [None] * len(devs)

    def spread(s, name, head):
        out = []
        for d in s.devs:
            h = ValueHead(s.back[0].d) if name == 'value' else OutcomeHead(s.back[0].d)
            h.load_state_dict({k: v.cpu() for k, v in head.state_dict().items()})
            out.append(h.to(d).eval().requires_grad_(False))
        setattr(s, name, out)

    def features(s, nums):
        """zH for a batch, computed on all devices in parallel, returned on the first."""
        parts = np.array_split(np.arange(len(nums)), len(s.devs))
        out = [None] * len(s.devs)

        def run(i):
            out[i] = s.back[i].features(torch.from_numpy(nums[parts[i]]).to(s.devs[i]))
        th = [threading.Thread(target=run, args=(i,)) for i in range(1, len(s.devs))]
        [t.start() for t in th]
        run(0)
        [t.join() for t in th]
        return torch.cat([o.to(s.devs[0]) for o in out])


# ============================================================================ head training
def load_train(path, quick):
    files = sorted(glob.glob(os.path.join(path, 'train_*.npz')))
    assert files, f'no train_*.npz in {path}'
    parts = [dict(np.load(f)) for f in (files[:1] if quick else files)]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def flip(rng, *boards):
    """The same random left-right / up-down flip for every board array of a batch."""
    sy, sx = (slice(None, None, int(v)) for v in rng.choice([1, -1], 2))
    return [np.ascontiguousarray(b.reshape(-1, H, W)[:, sy, sx]).reshape(len(b), -1) for b in boards]


def fit(head, nets, n, batch_loss, minutes, bs, lr, name, max_epochs, seed=0):
    """Time-boxed AdamW with cosine decay; stops at max_epochs passes over the data even if time is left."""
    dev = nets.devs[0]
    head = head.to(dev).train()
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.02)
    rng = np.random.default_rng(seed)
    per_epoch = max(1, n // bs)
    total = max_epochs * per_epoch
    t0, step, avg = time.time(), 0, None
    while True:
        frac = max((time.time() - t0) / (60 * minutes), step / total)
        if frac >= 1:
            break
        if step % per_epoch == 0:
            order = rng.permutation(n)
        at = step % per_epoch * bs
        for g in opt.param_groups:
            g['lr'] = lr * min(1, (step + 1) / 100) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * frac)))
        loss = batch_loss(head, np.sort(order[at:at + bs]), rng)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        step += 1
        avg = loss.item() if avg is None else 0.98 * avg + 0.02 * loss.item()
        if step % 100 == 0:
            log(f'  {name}: step {step}, {step * bs / n:.2f} epochs, loss {avg:.4f}, {step * bs / (time.time() - t0):.0f} positions/s')
    return head.eval(), dict(steps=step, epochs=step * bs / n, loss=avg, minutes=(time.time() - t0) / 60)


def train_value(nets, d, minutes, bs):
    dev = nets.devs[0]
    hold = d['game'] % 20 == 0                             # 5% of the games are never trained on
    tr, te = np.flatnonzero(~hold), np.flatnonzero(hold)[:8000]

    def forward(head, idx, rng=None):
        nums, pq = d['nums'][idx], d['pq'][idx]
        if rng is not None:
            nums, pq = flip(rng, nums, pq)
        z = nets.features(nums)
        return head(z, planes(torch.from_numpy(nums).to(dev), torch.from_numpy(pq).to(dev)), torch.from_numpy(d['sc'][idx]).to(dev))

    def loss(head, i, rng):
        idx = tr[i]
        return F.binary_cross_entropy_with_logits(forward(head, idx, rng), torch.from_numpy(d['y'][idx]).float().to(dev))

    torch.manual_seed(0)
    head, info = fit(ValueHead(nets.back[0].d), nets, len(tr), loss, minutes, bs, 1e-3, 'value head', 3)
    with torch.no_grad():
        p = torch.cat([torch.sigmoid(forward(head, te[i:i + bs])) for i in range(0, len(te), bs)]).cpu().numpy()
    y = d['y'][te].astype(float)
    base = d['y'][tr].mean()
    ll = lambda q: float(-np.mean(y * np.log(q + 1e-7) + (1 - y) * np.log(1 - q + 1e-7)))
    bins = [(float(p[m].mean()), float(y[m].mean()), int(m.sum())) for m in
            ((p >= i / 10) & (p < (i + 1) / 10 + (i == 9)) for i in range(10)) if m.any()]
    info.update(heldout_logloss=ll(p), heldout_logloss_constant=ll(np.full_like(p, base)), heldout_auc=auc(p, y), calibration=bins)
    log(f"  value head on held-out games: log loss {info['heldout_logloss']:.4f} (constant guess "
        f"{info['heldout_logloss_constant']:.4f}), AUC {info['heldout_auc']:.3f}")
    nets.spread('value', head)
    return info


def auc(p, y):
    r = np.empty(len(p))
    r[np.argsort(p, kind='stable')] = np.arange(1, len(p) + 1)
    n1 = y.sum()
    return float((r[y > 0].sum() - n1 * (n1 + 1) / 2) / max(n1 * (len(y) - n1), 1))


def train_outcome(nets, d, minutes, bs):
    dev = nets.devs[0]
    hold = d['s_game'] % 20 == 0
    tr, te = np.flatnonzero(~hold), np.flatnonzero(hold)[:4000]

    def target(mines):
        m = torch.from_numpy(mines).to(dev).view(-1, 1, H, W).float()
        n = (F.conv2d(m, torch.ones(1, 1, 3, 3, device=dev), padding=1) - m).round().long()
        return torch.where(m > 0, 9, n).squeeze(1)

    def ce(head, idx, rng=None):
        nums, pq, mines = d['s_nums'][idx], d['s_pq'][idx], np.unpackbits(d['s_mines'][idx], axis=1)[:, :W * H]
        if rng is not None:
            nums, pq, mines = flip(rng, nums, pq, mines)
        t = torch.from_numpy(nums).to(dev)
        pl = planes(t, torch.from_numpy(pq).to(dev))
        out = head(nets.features(nums), pl)
        w = pl[:, 3] * (0.25 + 0.75 * rm.frontier(t.view(-1, H, W) >= 0).float())
        return (F.cross_entropy(out, target(mines), reduction='none') * w).sum() / w.sum()

    torch.manual_seed(1)
    head, info = fit(OutcomeHead(nets.back[0].d), nets, len(tr), lambda h, i, r: ce(h, tr[i], r), minutes, bs, 1e-3, 'outcome head', 3)
    with torch.no_grad():
        info['heldout_ce'] = float(np.mean([ce(head, te[i:i + bs]).item() for i in range(0, len(te), bs)]))
    log(f"  outcome head on held-out games: cross-entropy {info['heldout_ce']:.4f} nats per cell")
    nets.spread('outcome', head)
    return info


# ============================================================================ playing (CPU workers = solver, GPUs = heads)
def worker_step(task):
    """Advance one game to its next guess. task = (mines, nums or None, click or None, player).
    Returns ('won'|'lost',) or ('guess', nums, candidate cells, their exact P(mine), what the network needs)."""
    mines, nums, click, player = task
    if nums is None:
        nums = E.new_game(mines, W, H)
    else:
        nums = list(np.frombuffer(nums, np.int8).tolist())
    if click is not None and not E.open_cell(nums, mines, click, NB):
        return ('lost',)
    pos = E.advance(nums, mines, W, H, M)
    if pos is None:
        return ('won',)
    cells = E.candidates(pos)
    risk = [pos.probs[c] for c in cells]
    raw = np.array(nums, np.int8).tobytes()
    if player == 'outcome':
        return 'guess', raw, cells, risk, E.quantise(pos.probs)
    kids = E.expand(pos, cells)
    which = np.array([k[0] for k in kids], np.int16)
    prob = np.array([k[2] for k in kids], np.float64)
    won = np.array([k[3].covered.bit_count() == M for k in kids])
    cn = np.stack([np.array(E.child_nums(nums, cells[a], n), np.int8) for a, n, _, _ in kids])
    pq = np.frombuffer(b''.join(E.quantise(k[3].probs) for k in kids), np.uint8).reshape(len(kids), -1)
    sc = np.array([E.scalars(k[3]) for k in kids], np.float32)
    return 'guess', raw, cells, risk, (which, prob, won, cn, pq, sc)


@torch.no_grad()
def choose_value(nets, g, guesses, bs):
    """Q(cell) = sum_n P(safe and shows n) * V(child); V = 1 where the child is already won."""
    cn, pq, sc = (np.concatenate([x[4][j] for x in guesses]) for j in (3, 4, 5))
    dev, v = nets.devs[g], []
    for i in range(0, len(cn), bs):
        t = torch.from_numpy(cn[i:i + bs]).to(dev)
        z = nets.back[g].features(t)
        v.append(torch.sigmoid(nets.value[g](z, planes(t, torch.from_numpy(pq[i:i + bs]).to(dev)), torch.from_numpy(sc[i:i + bs]).to(dev))))
    v = torch.cat(v).double().cpu().numpy()
    out, at = [], 0
    for _, _, cells, risk, (which, prob, won, *_) in guesses:
        q = np.bincount(which, prob * np.where(won, 1.0, v[at:at + len(which)]), len(cells))
        at += len(which)
        out.append((cells[int(q.argmax())], risk[int(q.argmax())] - risk[0]))
    return out, len(cn)


@torch.no_grad()
def choose_outcome(nets, g, guesses, bs, lam):
    """log P(safe) (exact) + lambda * entropy of the predicted number, given that the cell is safe."""
    dev, ent = nets.devs[g], []
    nums = np.stack([np.frombuffer(x[1], np.int8) for x in guesses])
    pq = np.stack([np.frombuffer(x[4], np.uint8) for x in guesses])
    for i in range(0, len(nums), bs):
        t = torch.from_numpy(nums[i:i + bs]).to(dev)
        lp = F.log_softmax(nets.outcome[g](nets.back[g].features(t), planes(t, torch.from_numpy(pq[i:i + bs]).to(dev)))[:, :9], 1)
        ent.append(-(lp.exp() * lp).sum(1).flatten(1))
    ent = torch.cat(ent).double().cpu().numpy()
    out = []
    for e, (_, _, cells, risk, _) in zip(ent, guesses):
        s = [math.log(max(1 - r, 1e-12)) + lam * e[c] for c, r in zip(cells, risk)]
        b = int(np.argmax(s))
        out.append((cells[b], risk[b] - risk[0]))
    return out, len(nums)


def play_block(nets, g, pool, seeds, player, bs, lam=0.0):
    """Play a block of boards to the end. Returns per-board (won, guesses, guesses that were not the safest cell)."""
    mines = [E.make_board(W, H, M, int(s)) for s in seeds]
    res = np.zeros((len(seeds), 3), np.int16)
    tasks, ids, evals = [(m, None, None, player) for m in mines], list(range(len(seeds))), 0
    while ids:
        steps = pool.map(worker_step, tasks, chunksize=4)
        for i, s in zip(ids, steps):
            res[i, 0] = s[0] == 'won'
        live = [(i, s) for i, s in zip(ids, steps) if s[0] == 'guess']
        if not live:
            break
        gs = [s for _, s in live]
        picks, n = choose_value(nets, g, gs, bs) if player == 'value' else choose_outcome(nets, g, gs, bs, lam)
        evals += n
        for (i, _), (_, extra) in zip(live, picks):
            res[i, 1] += 1
            res[i, 2] += extra > 1e-9
        ids = [i for i, _ in live]
        tasks = [(mines[i], s[1], c, player) for (i, s), (c, _) in zip(live, picks)]
    return res, evals


def play_many(nets, pool, seeds, player, minutes, block, bs, lam=0.0, quiet=False):
    """Blocks of boards in fixed order until the time is up. A block that has started is always finished, so which
    boards are counted never depends on how the games went. Returns (seeds played, results)."""
    blocks = [seeds[i:i + block] for i in range(0, len(seeds), block)]
    done, lock, t0, nxt = {}, threading.Lock(), time.time(), [0]
    errors = []

    def run(g):
        try:
            while True:
                with lock:
                    b = nxt[0]
                    spent = (time.time() - t0) / 60
                    per = spent / max(len(done), 1) * len(nets.devs)
                    if errors or b >= len(blocks) or (done and spent + 0.7 * per > minutes):
                        return
                    nxt[0] += 1
                r, n = play_block(nets, g, pool, blocks[b], player, bs, lam)
                with lock:
                    done[b] = r
                    if not quiet:
                        a = np.concatenate(list(done.values()))
                        log(f'  {player}: {len(a)} boards, win {100 * a[:, 0].mean():.1f}%  ({n / len(r):.0f} network positions per game)')
        except Exception as e:                             # surface worker errors instead of hanging
            errors.append(e)
    th = [threading.Thread(target=run, args=(g,)) for g in range(len(nets.devs))]
    [t.start() for t in th]
    [t.join() for t in th]
    if errors:
        raise errors[0]
    ks = sorted(done)
    return np.concatenate([blocks[k] for k in ks]), np.concatenate([done[k] for k in ks])


@torch.no_grad()
def hrm_alone(back, seeds, chunk):
    """The frozen HRM with its own policy (minesweeper_rm.play: latent state carried between moves, no solver)."""
    won_all = []
    dev = back.dev
    for s in range(0, len(seeds), chunk):
        mines = np.stack([np.frombuffer(E.make_board(W, H, M, int(x)), np.uint8) for x in seeds[s:s + chunk]])
        mines = torch.from_numpy(mines).to(dev).view(-1, H, W).bool()
        mf = mines.float().unsqueeze(1)
        counts = (F.conv2d(mf, torch.ones(1, 1, 3, 3, device=dev), padding=1) - mf).squeeze(1).round().long()
        rev = rm.first_click(mines, counts)
        B = len(mines)
        sa, sb = back.net.init_state(B, H, W)
        alive = torch.ones(B, dtype=torch.bool, device=dev)
        won = (~rev & ~mines).sum((1, 2)) == 0
        while True:
            idx = (alive & ~won).nonzero().squeeze(1)
            if not idx.numel():
                break
            r, mi, c = rev[idx], mines[idx], counts[idx]
            st, x = [sa[idx], sb[idx]], rm.encode(r, c, M)
            with rm.autocast(back.amp):
                for _ in range(back.S):
                    st, logits = back.net.segment(st, x)
            sa[idx], sb[idx] = st[0].to(sa.dtype), st[1].to(sb.dtype)
            click = rm.policy_clicks(torch.sigmoid(logits.float()), r, back.thr)
            hit = (click & mi).any((1, 2))
            rev[idx] = nr = rm.flood(r | (click & ~mi), mi, c)
            alive[idx[hit]] = False
            won[idx] = ((~nr & ~mi).sum((1, 2)) == 0) & ~hit
        won_all.append((won & alive).cpu().numpy())
    return np.concatenate(won_all).astype(np.int16)


# ============================================================================ statistics
def mcnemar(b, c):
    """Exact two-sided McNemar test from the discordant counts."""
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    lg = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2) for i in range(k + 1)]
    return min(1.0, 2 * math.exp(max(lg)) * sum(math.exp(v - max(lg)) for v in lg))


def compare(won, ref):
    """Paired difference in win rate (points) on the same boards, 95% CI and McNemar p."""
    won, ref = np.asarray(won, float), np.asarray(ref, float)
    d = won - ref
    se = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else float('nan')
    b, c = int((d > 0).sum()), int((d < 0).sum())
    return dict(boards=len(d), win=float(won.mean()), ci95=rm.wilson(int(won.sum()), len(won)), greedy_win=float(ref.mean()),
                diff_points=100 * float(d.mean()), diff_ci95=[100 * float(d.mean() - 1.96 * se), 100 * float(d.mean() + 1.96 * se)],
                only_this_won=b, only_greedy_won=c, p=mcnemar(b, c))


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True, help='folder with train_*.npz and exact_players_*.npz')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', default='results')
    ap.add_argument('--value_minutes', type=float, default=14)
    ap.add_argument('--outcome_minutes', type=float, default=4)
    ap.add_argument('--eval_minutes', type=float, default=45, help='time box for the value player')
    ap.add_argument('--outcome_eval_minutes', type=float, default=5)
    ap.add_argument('--val_boards', type=int, default=2000, help='validation boards for choosing lambda')
    ap.add_argument('--lambdas', default='0.01,0.03,0.1,0.3')
    ap.add_argument('--hrm_boards', type=int, default=4000)
    ap.add_argument('--replay_boards', type=int, default=8000, help='used only if the stored exact results do not reproduce')
    ap.add_argument('--block', type=int, default=256)
    ap.add_argument('--bs', type=int, default=512)
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--device', help='e.g. cpu (default: every GPU)')
    ap.add_argument('--quick', action='store_true', help='one data file and tiny sizes, to test the plumbing')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pool = mp.get_context('spawn').Pool(a.workers)         # started before CUDA is touched
    files = sorted(glob.glob(os.path.join(a.data, 'exact_players_*.npz')))
    assert files, f'no exact_players_*.npz in {a.data}'
    ex = [np.load(f) for f in files]
    seeds, won, players = np.concatenate([e['seed'] for e in ex]), np.concatenate([e['won'] for e in ex]), list(ex[0]['players'])
    order = np.argsort(seeds)
    seeds, won = seeds[order], won[order]
    assert len(np.unique(seeds)) == len(seeds) and seeds.min() >= D.SEED['test']
    again = np.array(pool.starmap(D.play_exact, [(int(s), 'greedy') for s in seeds[:200]]))[:, 0]
    same = bool((again == won[:200, 0]).all())
    if same:
        log(f'{len(seeds)} test boards; greedy player replayed on 200 of them: identical results')
    else:                                                  # another NumPy could draw other boards from the same seeds
        seeds = seeds[:a.replay_boards]
        log(f'stored exact results do not reproduce with NumPy {np.__version__}: replaying the exact players on {len(seeds)} boards')
        won = np.concatenate(pool.map(D.exact_chunk, [(int(s), min(50, len(seeds) - i)) for i, s in
                                                      list(enumerate(seeds))[::50]], chunksize=1))[:, :, 0]

    devs = [a.device] if a.device else [f'cuda:{i}' for i in range(torch.cuda.device_count())] or ['cpu']
    nets = Nets(a.ckpt, devs)
    b0 = nets.back[0]
    log(f"{len(devs)} device(s) {[torch.cuda.get_device_name(d) if d != 'cpu' else 'cpu' for d in devs]}; frozen "
        f"{b0.meta['name']} ({b0.meta['params']:,} parameters, {b0.meta['updates']:,} updates)")
    before = {k: v.clone() for k, v in b0.net.state_dict().items()}
    d = load_train(a.data, a.quick)
    log(f"training data: {len(d['y']):,} afterstates from {len(np.unique(d['game'])):,} games, {len(d['s_nums']):,} guess positions")

    R = dict(settings=vars(a), checkpoint=b0.meta, training={}, players={}, per_board={})

    ctrl = [np.load(f) for f in sorted(glob.glob(os.path.join(a.data, 'scalar_players_*.npz')))]
    ctrl = {int(s): int(v) for c in ctrl for s, v in zip(c['seed'], c['won'])} if same else {}

    def add(name, sd, w, guesses=None, other=None, **extra):
        idx = np.searchsorted(seeds, sd)
        r = compare(w, won[idx, 0])
        if guesses is not None:
            r.update(guesses_per_game=float(np.mean(guesses)), not_safest_share=float(np.sum(other) / max(np.sum(guesses), 1)))
        r.update(vs_two_step=compare(w, won[idx, players.index('two_step')]), **extra)
        both = [i for i, s in enumerate(sd) if int(s) in ctrl]
        if len(both) > 1:
            r['vs_scalar_value'] = compare(np.asarray(w)[both], [ctrl[int(sd[i])] for i in both])
        R['players'][name] = r
        R['per_board'][name] = dict(first_seed=int(sd[0]), won=''.join(str(int(v)) for v in w))
        lo, hi = r['diff_ci95']
        log(f"{name:10s} {100 * r['win']:5.2f}%  vs greedy {100 * r['greedy_win']:5.2f}% on the same {r['boards']} boards: "
            f"{r['diff_points']:+.2f} points (95% CI {lo:+.2f} to {hi:+.2f}), p = {r['p']:.3g}")
        json.dump(R, open(os.path.join(a.out, 'results.json'), 'w'), indent=1, default=float)

    for j, p in enumerate(players):
        add(str(p), seeds, won[:, j])
    if ctrl:
        sd = np.array(sorted(ctrl))
        add('scalar_value', sd, np.array([ctrl[int(s)] for s in sd]))

    log('training the outcome head')
    R['training']['outcome'] = train_outcome(nets, d, a.outcome_minutes, a.bs // 2)
    log('training the value head')
    R['training']['value'] = train_value(nets, d, a.value_minutes, a.bs)
    del d
    assert all(torch.equal(v, before[k]) for k, v in b0.net.state_dict().items()), 'the HRM must stay frozen'
    torch.save(dict(value=nets.value[0].state_dict(), outcome=nets.outcome[0].state_dict(), scalars=E.SCALARS),
               os.path.join(a.out, 'heads.pt'))

    log('choosing lambda for the outcome head on validation boards')
    val = np.arange(D.SEED['val'], D.SEED['val'] + a.val_boards)
    tried = {}
    for lam in [float(v) for v in a.lambdas.split(',')]:
        _, r = play_many(nets, pool, val, 'outcome', 1e9, a.block, a.bs, lam, quiet=True)
        tried[lam] = float(r[:, 0].mean())
        log(f'  lambda {lam:g}: {100 * tried[lam]:.2f}% on {len(r)} validation boards')
    lam = max(tried, key=tried.get)
    sd, r = play_many(nets, pool, seeds, 'outcome', a.outcome_eval_minutes, a.block, a.bs, lam, quiet=True)
    add('outcome', sd, r[:, 0], r[:, 1], r[:, 2], lam=lam, validation=tried)

    n = min(a.hrm_boards, len(seeds))
    t = time.time()
    parts, out = np.array_split(seeds[:n], len(devs)), [None] * len(devs)
    th = [threading.Thread(target=lambda g=g: out.__setitem__(g, hrm_alone(nets.back[g], parts[g], a.block))) for g in range(len(devs))]
    [x.start() for x in th]
    [x.join() for x in th]
    add('hrm_alone', seeds[:n], np.concatenate(out), seconds=time.time() - t)

    log(f'value head + one-step lookahead, up to {a.eval_minutes:g} minutes')
    sd, r = play_many(nets, pool, seeds, 'value', a.eval_minutes, a.block, a.bs)
    add('value', sd, r[:, 0], r[:, 1], r[:, 2])
    R['minutes'] = (time.time() - T0) / 60
    json.dump(R, open(os.path.join(a.out, 'results.json'), 'w'), indent=1, default=float)
    log('done')
    pool.close()


if __name__ == '__main__':
    main()
