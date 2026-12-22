#!/usr/bin/env python
"""HRM vs TRM agents for Minesweeper: train on a GPU (e.g. Kaggle) or CPU, evaluate on any board size.

  train:  python minesweeper_rm.py train --arch hrm --minutes 30 --out .
          python minesweeper_rm.py train --arch trm --minutes 30 --out .
  eval:   python minesweeper_rm.py eval --ckpt hrm.pt --boards 9x9x10,16x16x40,30x16x99 --games 1000

Board spec is WIDTHxHEIGHTxMINES (Windows expert = 30x16x99). Rule: the first click (top-left corner) is never a mine.

The two agents share everything except the recurrent core:
  HRM (Wang et al. 2025; HRM-Agent, Dang & Rawlinson 2025): separate slow H and fast L modules, N cycles of T L-steps
      followed by one H-step; one-step gradient (only the final L and H updates are backpropagated).
  TRM (Jolicoeur-Martineau 2025): one shared network; latent z is refined n times from (x, y, z), then the answer
      state y from (y, z); T recursions, the first T-1 without gradients, full backprop through the last one.
Shared: residual 3x3-conv blocks with a global-pool bias and post-RMSNorm (one model plays every board size);
deep supervision (S segments per move, one optimizer step each); latent state carried across moves (HRM-Agent
"carry Z"); EMA weights (kept only if they beat the live weights after training); 2-layer per-cell head trained with gamma=0 hindsight targets, i.e. P(mine) for every cell.
Policy: reveal every cell with P(mine) < thr; if there is none, reveal the single safest cell.

Deep recursion (strategy 1): --full_grad backpropagates HRM through its whole last cycle (as TRM does), and
--warm_segments K runs 0..K extra gradient-free segments before each move's supervised ones, so more thinking at play
time keeps helping. Measure it with: eval --segments_sweep 1,2,4,8,16 (same boards for every setting).

On-policy recovery (strategy 2): with --p_agent 0.7 --recover, most training games are played by the agent itself and
continue past its mistakes, which get extra loss weight (--mistake_weight). Supervised first, then the agent's own
games, as in AlphaGo; continuing from mistakes follows DAgger. Fine-tune an existing checkpoint with --init.

Multi-scale HRM (strategy 3): --h_scale 2 runs the H module on a 2x coarser grid, so H carries long-range constraints
and L does local deductions. It changes the architecture, so it trains from scratch (no --init from older checkpoints).

Multi-scale TRM (strategy 4): --arch trm --z_scale 2 keeps TRM's reasoning state z on a 2x coarser grid while the
answer state y stays at full resolution (see trm.py). Architecture change, so it trains from scratch.

Propagation network (strategy 5, prop.py): --arch prop applies one small shared block many times (--iters, trained on
a random count from --iters_min), re-injecting the input every iteration, as in Value Iteration Networks / recurrent
"deep thinking" nets. A third form of recursion to compare with HRM and TRM. Measure with eval --iters_sweep 5,10,30,60.

Decision-time latent optimization (strategy 6; "reasoning as optimization", after CompressARC / energy-based models /
MPC in latent space): the game rules define an energy on the predicted mine probabilities (clue sums around revealed
cells, total mine count; no solver). eval --opt_steps K runs K gradient steps on an additive offset to the answer
state (what the head reads: state[0], or zL + up(zH) for a multi-scale HRM) per move to lower that energy before the
policy acts (--opt_lr, --opt_beta = step size and offset penalty); the offset is never carried to the next move.
train --consistency_weight w adds w * energy to the per-segment BCE loss so the network itself learns to respect the
rules. Both are off by default.

Dreaming + search + value head (strategy 7; after World Models / Dreamer, MuZero / AlphaZero and actor-critic):
train --dream_weight w adds two input channels of hypothesised cells (assumed mine / assumed safe) and teaches the
network P(mine | visible board, hypotheses) by showing it the true labels of a random share of the covered cells;
at play time it then imagines full mine layouts a few cells at a time (dream). train --value fits a critic,
P(the agent wins from here), on the agent's own games, as a probe on the detached state. eval --search uses both on
forced guesses only: the --search_k safest cells are each tried on --dreams imagined layouts, the network thinks on
each imagined next position and the critic scores it; the cell with the best (1 - P(mine)) * mean value is clicked.
No solver anywhere: dreams, values and choices all come from the network. Every eval also reports how many losses
came from a forced guess.

Feed-forward baseline (ff.py): --arch ff stacks distinct blocks applied once, with no recursion and no memory between
moves: the non-recursive control for "is recursion better?". --blocks 8 matches HRM medium's parameters, --blocks 48
its depth of computation.

Files: this script (environment, HRM, training, evaluation, CLI), models_common.py (shared blocks), trm.py (TRM),
prop.py (propagation network) and ff.py (feed-forward baseline). Keep the five files in the same folder.
"""
import argparse, contextlib, copy, json, math, os, shutil, time
import torch, torch.nn as nn, torch.nn.functional as F

from models_common import Core, Reasoner, down, down_mask, input_mask, up
from trm import TRM
from prop import Prop
from ff import FF


# ============================================================================ environment (batched, any device)
# Rectangular boards by default. The functions taking mask=None also play boards of any shape: mask (B,H,W) bool marks
# the cells that exist (holes, irregular outlines, padding in a batch of mixed sizes); cells off it hold no mines, are
# never revealed, opened or counted, and encode() marks them in its on-board channel, which the models read.
def new_boards(B, W, H, M, dev):
    r = torch.rand(B, H * W, device=dev)
    r[:, 0] = -1.0                                            # first click (top-left) is never a mine
    mines = torch.zeros(B, H * W, dtype=torch.bool, device=dev)
    mines.scatter_(1, r.topk(M, dim=1).indices, True)
    mines = mines.view(B, H, W)
    mf = mines.float().unsqueeze(1)
    counts = (F.conv2d(mf, torch.ones(1, 1, 3, 3, device=dev), padding=1) - mf).squeeze(1).round().long()
    return mines, counts


def flood(rev, mines, counts, mask=None):
    valid = torch.ones_like(mines) if mask is None else mask
    rev = rev & valid
    zero = (counts == 0) & ~mines & valid
    while True:
        grown = F.max_pool2d((rev & zero).float().unsqueeze(1), 3, 1, 1).squeeze(1) > 0
        nxt = rev | (grown & ~mines & valid)
        if torch.equal(nxt, rev):
            return nxt
        rev = nxt


def first_click(mines, counts, mask=None, openings=None):
    """Open the first cell: the top-left corner, or per board the flat index in openings (B,)."""
    rev = torch.zeros_like(mines)
    if openings is None:
        rev[:, 0, 0] = True
    else:
        rev.flatten(1).scatter_(1, openings[:, None], True)
    return flood(rev, mines, counts, mask)


def frontier(rev, mask=None):
    result = (F.max_pool2d(rev.float().unsqueeze(1), 3, 1, 1).squeeze(1) > 0) & ~rev
    return result if mask is None else result & mask


def encode(rev, counts, M, mask=None):
    """12 input channels: clue one-hot (9, revealed cells), covered, on board, mine density of the covered cells.
    M: mines per board, a number or a (B,) tensor."""
    B, H, W = rev.shape
    valid = torch.ones_like(rev) if mask is None else mask
    oh = F.one_hot(counts.clamp(0, 8), 9).permute(0, 3, 1, 2).float() * (rev & valid).unsqueeze(1)
    unrev = (valid & ~rev).float().unsqueeze(1)
    on = valid.float().unsqueeze(1)
    total = torch.as_tensor(M, device=rev.device, dtype=torch.float32).reshape(-1, 1, 1, 1)
    dens = (total / unrev.sum((2, 3), keepdim=True).clamp(min=1)).expand(B, 1, H, W)
    return torch.cat([oh, unrev, on, dens * on], 1)          # channel 10 (on board) = models_common.MASK_CH


def policy_clicks(pm, rev, thr, mask=None):
    """Reveal every cell with P(mine) < thr, plus the single safest cell (so there is always a move)."""
    B = pm.shape[0]
    valid = ~rev if mask is None else mask & ~rev
    pm = pm.masked_fill(~valid, 2.0)
    click = pm < thr
    click.view(B, -1).scatter_(1, pm.reshape(B, -1).argmin(1, keepdim=True), True)
    return click & valid


# ============================================================================ rule energy and latent refinement
def _nbr_kernel(dev):
    """3x3 ones kernel with centre 0: conv with it = sum over the 8 neighbours."""
    k = torch.ones(1, 1, 3, 3, device=dev)
    k[0, 0, 1, 1] = 0
    return k


def rule_energy(p, rev, counts, M, w_clue=1.0, w_global=1.0, mask=None):
    """How badly mine probabilities p (B,H,W) violate the game rules (only clue numbers and the mine count).

    Only covered cells count: q = p * ~rev (while a game is alive every mine is covered, and revealed neighbours are
    never mines, so the expected number of mines around a revealed cell is the sum of q over its 8 neighbours).
      clue   = mean over revealed cells with >= 1 covered neighbour of (sum_nbrs q - clue)^2
      global = (sum q - M)^2 / (number of covered cells). If each covered cell were an independent Bernoulli(q),
               Var(sum) <= n_covered / 4, so this is (up to a constant) a squared z-score: O(1) on every board size,
               instead of growing with the board like the raw squared error would.
    Both are per board, so magnitudes are comparable across sizes. Returns (energy, clue, global), each (B,).
    Zero when q is the true mine indicator on covered cells. mask: the board's cells (off-board cells are neither
    covered nor revealed). M: a number or a (B,) tensor.
    """
    p = p.float()
    valid = torch.ones_like(rev) if mask is None else mask
    cov = (valid & ~rev).float().unsqueeze(1)
    q = p.unsqueeze(1) * cov
    k = _nbr_kernel(p.device)
    nsum = F.conv2d(q, k, padding=1).squeeze(1)
    cmask = (rev & valid & (F.conv2d(cov, k, padding=1).squeeze(1) > 0)).float()
    clue = (((nsum - counts.float()) ** 2) * cmask).sum((1, 2)) / cmask.sum((1, 2)).clamp(min=1)
    glob = (q.sum((1, 2, 3)) - torch.as_tensor(M, device=p.device, dtype=torch.float32)) ** 2 \
        / cov.sum((1, 2, 3)).clamp(min=1)
    return w_clue * clue + w_global * glob, clue, glob


def refine(model, state0, rev, counts, M, steps, lr=0.01, beta=0.1, w_clue=1.0, w_global=1.0, mask=None):
    """Decision-time optimization in latent space: find an additive offset delta on the answer state model.readout(state0) that
    lowers rule_energy(sigmoid(head(readout + delta))) + beta * mean(delta^2), and return the refined logits (B,H,W).

    Works for every backbone, since logits = head(model.readout(state)) (HRM zH, or zL + up(zH) when the head reads L;
    TRM y; propagation net z). Only delta gets
    gradients (torch.autograd.grad w.r.t. delta): model weights never change and no .grad is accumulated on them.
    Runs in float32 with autocast off, also inside play()'s @torch.no_grad() fp16 evaluation.
    The refined offset is NOT returned as state: the latent state carried to the next move stays the network's own,
    so the optimizer cannot drift the recurrent dynamics off the distribution the network was trained on.

    Optimizer: Adam (hand-rolled, bias-corrected, on delta only), with per-board backtracking. Adam's per-coordinate
    normalised step makes lr a step size in latent units, independent of the head's gradient scale: on the same
    positions plain SGD needed a ~30x different lr for the HRM and TRM checkpoints. But that same normalisation moves
    even cells with tiny gradients by ~lr, which overshoots when the energy is already near 0 (seen with HRM). So a
    step that raises a board's objective is rejected (delta goes back to that board's best point) and that board's
    lr is halved; the logits returned are each board's best iterate, so the objective never ends above its start.
    """
    if steps <= 0:
        return model.head(model.readout(state0)).squeeze(1).float()
    dev = state0[0].device
    no_amp = torch.autocast('cuda', enabled=False) if dev.type == 'cuda' else contextlib.nullcontext()  # torch 2.2
    with torch.enable_grad(), no_amp:                         # has no autocast for 'mps', so only touch it on CUDA
        z = model.readout(state0).detach().float()
        B = z.shape[0]
        delta = torch.zeros_like(z, requires_grad=True)
        m, v = torch.zeros_like(z), torch.zeros_like(z)
        lrb = torch.full((B, 1, 1, 1), float(lr), device=dev)            # per-board step size
        b1, b2, eps = 0.9, 0.999, 1e-8
        best_obj = best_logits = best_delta = best_g = None
        if mask is None:
            pen = lambda dl: (dl ** 2).mean((1, 2, 3))
        else:                                                             # mean over the board's cells only, so
            mf = mask.float().unsqueeze(1)                                # padding does not dilute the penalty
            pen = lambda dl: (dl ** 2 * mf).sum((1, 2, 3)) / (mf.sum((1, 2, 3)) * dl.shape[1]).clamp(min=1)
        for t in range(steps + 1):
            logits = model.head(z + delta).squeeze(1)
            obj = (rule_energy(torch.sigmoid(logits), rev, counts, M, w_clue, w_global, mask)[0]
                   + beta * pen(delta))                                   # (B,): boards are independent
            g, = torch.autograd.grad(obj.sum(), delta) if t < steps else (None,)
            with torch.no_grad():
                obj, logits = obj.detach(), logits.detach()
                if best_obj is None:
                    best_obj, best_logits, best_delta, best_g = obj, logits, delta.detach().clone(), g
                else:
                    ok = obj < best_obj
                    k = ok.view(B, 1, 1, 1)
                    best_obj = torch.where(ok, obj, best_obj)
                    best_logits = torch.where(k.view(B, 1, 1), logits, best_logits)
                    best_delta = torch.where(k, delta, best_delta)
                    lrb = torch.where(k, lrb, lrb * 0.5)                   # rejected step: back off
                    if g is not None:
                        best_g = torch.where(k, g, best_g)
                if t == steps:
                    break
                g = best_g                                                # step from each board's best point
                m.mul_(b1).add_(g, alpha=1 - b1)
                v.mul_(b2).addcmul_(g, g, value=1 - b2)
                step = lrb * (m / (1 - b1 ** (t + 1))) / ((v / (1 - b2 ** (t + 1))).sqrt() + eps)
                delta = (best_delta - step).requires_grad_(True)
        return best_logits.float()


# ============================================================================ dreaming, value head and search (strategy 7)
def enc(cin, rev, counts, M, hyp=None, mask=None):
    """encode() plus, for a dreaming model (cin 14), two hypothesis channels: cells assumed to be mines / safe."""
    x = encode(rev, counts, M, mask)
    if cin == 12:
        return x
    hm, hs = hyp if hyp is not None else (torch.zeros_like(rev), torch.zeros_like(rev))
    return torch.cat([x, hm.float().unsqueeze(1), hs.float().unsqueeze(1)], 1)


def load_weights(model, sd):
    """load_state_dict that also accepts weights with fewer input channels (the new ones get zero weights), so a
    trained 12-channel model can be warm-started as a dreaming 14-channel one and, with no hypotheses, plays as before."""
    sd = {k: v.float() for k, v in sd.items()}
    w, cin = sd['embed.weight'], model.embed.in_channels
    if w.shape[1] < cin:
        sd['embed.weight'] = torch.cat([w, w.new_zeros(w.shape[0], cin - w.shape[1], *w.shape[2:])], 1)
    model.load_state_dict(sd)


def hypotheses(rev, mines, frac, mask=None):
    """Training-time conditioning for dreaming: a share frac of the boards shows the true label of a random fraction
    u ~ U(0,1) of its covered cells in the hypothesis channels. Returns (board indices, assumed mines, assumed safe)."""
    sel = (torch.rand(rev.shape[0], device=rev.device) < frac).nonzero().squeeze(1)
    r, m = rev[sel], mines[sel]
    h = (torch.rand(r.shape, device=rev.device) < torch.rand(len(sel), 1, 1, device=rev.device)) & ~r
    if mask is not None:
        h &= mask[sel]
    return sel, h & m, h & ~m


@torch.no_grad()
def dream(model, st, rev, counts, M, n, rounds, amp, mask=None):
    """Imagine n full mine layouts per board that fit what is visible (as far as the network has learned to).
    MaskGIT-style: each of `rounds` passes predicts P(mine) for the covered cells not yet imagined, given those already
    imagined (hypothesis channels), and fixes the most confident share of them by sampling from those probabilities.
    One segment per pass from the move's state st, which is not changed. Returns (B, n, H, W) bool imagined mines."""
    B, H, W = rev.shape
    cin = model.embed.in_channels
    rp = lambda t: t.repeat_interleave(n, 0)
    sn, r, c = [rp(st[0]), rp(st[1])], rp(rev), rp(counts)
    mk = None if mask is None else rp(mask)
    Mn = M if not torch.is_tensor(M) or M.dim() == 0 else rp(M)
    hm, hs = torch.zeros_like(r), torch.zeros_like(r)
    for t in range(rounds):
        with autocast(amp):
            _, lg = model.segment(sn, enc(cin, r, c, Mn, (hm, hs), mk))
        p = torch.sigmoid(lg.float())
        free = ~r & ~hm & ~hs
        if mk is not None:
            free &= mk
        if t == rounds - 1:
            fix = free
        else:
            k = torch.ceil(free.sum((1, 2)).float() / (rounds - t)).long()
            conf = ((p - 0.5).abs() + 1e-3 * torch.rand_like(p)).masked_fill(~free, -1.0).view(len(r), -1)
            fix = (conf.argsort(1, descending=True).argsort(1) < k[:, None]).view_as(free) & free
        mine = torch.rand_like(p) < p
        hm |= fix & mine
        hs |= fix & ~mine
    return hm.view(B, n, H, W)


class ValueHead(nn.Module):
    """Critic: P(the agent wins this game from here), from what the mine head reads (model.readout(state): HRM zH, or
    zL + up(zH) for a multi-scale HRM; TRM y; prop z), mean- and max-pooled over the board,
    plus revealed fraction and mine density. Trained on detached features (a probe), so it never changes the mine head."""

    def __init__(s, d, hidden=256):
        super().__init__()
        s.net = nn.Sequential(nn.LayerNorm(2 * d + 2), nn.Linear(2 * d + 2, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(s, f):
        return s.net(f.float()).squeeze(1)


def value_features(z, rev, M, mask=None):
    """Critic input: z mean- and max-pooled over the board's cells, revealed fraction, mine density of covered cells."""
    z = z.float()
    M = torch.as_tensor(M, device=z.device, dtype=torch.float32)
    if mask is None:
        cov = (~rev).float().sum((1, 2))
        extra = torch.stack([1 - cov / rev[0].numel(), M / cov.clamp(min=1)], 1)
        return torch.cat([z.mean((2, 3)), z.amax((2, 3)), extra], 1)
    m = mask.unsqueeze(1)
    n = mask.float().sum((1, 2))
    cov = (mask & ~rev).float().sum((1, 2))
    extra = torch.stack([1 - cov / n.clamp(min=1), (M / cov.clamp(min=1)).expand_as(cov)], 1)
    zmean = (z * m).sum((2, 3)) / n.clamp(min=1)[:, None]
    zmax = z.masked_fill(~m, float('-inf')).amax((2, 3))
    return torch.cat([zmean, zmax, extra], 1)


class ValueReplay:
    """Ring buffer of (features, won) pairs from finished agent games, for training the critic."""

    def __init__(s, cap, dim, dev):
        s.f = torch.zeros(cap, dim, dtype=torch.float16, device=dev)
        s.y = torch.zeros(cap, device=dev)
        s.cap, s.n, s.i = cap, 0, 0

    def add(s, f, y):
        f, y = f[-s.cap:], y[-s.cap:]
        idx = (s.i + torch.arange(len(f), device=s.f.device)) % s.cap
        s.f[idx], s.y[idx] = f.to(s.f.dtype), y.float()
        s.i, s.n = (s.i + len(f)) % s.cap, min(s.n + len(f), s.cap)

    def sample(s, b):
        idx = torch.randint(0, s.n, (b,), device=s.f.device)
        return s.f[idx].float(), s.y[idx]


@torch.no_grad()
def search_pick(model, vhead, st_pre, st, p, rev, counts, M, S, k, n, rounds, amp, mask=None):
    """One-ply expectimax over dreamed boards, for forced guesses (no cell below the reveal threshold).
    Candidates: the k covered cells with the lowest P(mine). For each candidate c and each dreamed layout where c is
    safe, imagine opening c (its clue, and the flood if it is 0, come from the dream; known clues stay real), let the
    network think S segments on that imagined position from the carried state st, as it would next move, and ask the
    critic for P(win). Score(c) = (1 - P(mine at c)) * mean value over those dreams: the risk from the network's own
    marginal, the value of what opening c would reveal from the dreams. Returns the chosen flat cell index per board."""
    B, H, W = rev.shape
    cin = model.embed.in_channels
    valid = torch.ones_like(rev) if mask is None else mask
    pm = p.masked_fill(rev | ~valid, 2.0).view(B, -1)
    kk = max(1, min(k, int((valid & ~rev).sum((1, 2)).min())))
    cand = pm.topk(kk, 1, largest=False).indices                              # (B, kk)
    dm = dream(model, st_pre, rev, counts, M, n, rounds, amp, mask)           # (B, n, H, W)
    N = B * kk * n                                                            # imagined boards, ordered (b, cand, dream)
    ex = lambda t: t.view(B, 1, 1, H, W).expand(B, kk, n, H, W).reshape(N, H, W)
    mi = dm.unsqueeze(1).expand(B, kk, n, H, W).reshape(N, H, W)
    r0, c0 = ex(rev), ex(counts)
    v0 = None if mask is None else ex(mask)
    Mn = M if not torch.is_tensor(M) or M.dim() == 0 else M.repeat_interleave(kk * n, 0)
    click = torch.zeros(N, H * W, dtype=torch.bool, device=rev.device)
    click.scatter_(1, cand.view(B, kk, 1).expand(B, kk, n).reshape(N, 1), True)
    click = click.view(N, H, W)
    safe = ~(click & mi).any((1, 2))
    cd = F.conv2d(mi.float().unsqueeze(1), _nbr_kernel(rev.device), padding=1).squeeze(1).round().long()
    ci = torch.where(r0, c0, cd)
    r1 = flood(r0 | (click & ~mi), mi, ci, v0)
    s1 = [t.repeat_interleave(kk * n, 0) for t in st]
    x1 = enc(cin, r1, ci, Mn, None, v0)
    with autocast(amp):
        for _ in range(S):
            s1, _ = model.segment(s1, x1)
    v = torch.sigmoid(vhead(value_features(model.readout(s1), r1, Mn, v0)))
    left = ~r1 & ~mi if v0 is None else v0 & ~r1 & ~mi
    v = torch.where(left.sum((1, 2)) == 0, torch.ones_like(v), v)            # the dream is cleared: a win
    sf = safe.view(B, kk, n).float()
    vbar = (v.view(B, kk, n) * sf).sum(2) / sf.sum(2).clamp(min=1)
    score = (1 - pm.gather(1, cand)) * vbar
    return cand.gather(1, score.argmax(1, keepdim=True)).squeeze(1)


# ============================================================================ models
# Shared blocks are in models_common.py, the TRM core in trm.py; HRM stays here.
class HRM(Core):
    """state = (zH, zL). Per segment: N cycles x (T L-steps, then 1 H-step).

    Gradient: by default only through the last L and H step (HRM's one-step approximation, which assumes the recurrence
    has settled). With full_grad, through the whole last cycle (all T L-steps and the H-step), as TRM does.

    h_scale > 1 makes the hierarchy spatial as well as temporal (multi-scale HRM, after Value Iteration Networks and
    Cognitive Mapping): zH lives on a grid h_scale times coarser, so each H-step spreads information h_scale times
    further across the board; L works at full resolution on the upsampled zH. The head then reads zL + up(zH), since a
    coarse zH alone can't give per-cell answers. h_scale = 1 is the original HRM, unchanged.

    head_reads_l (default: on exactly when h_scale > 1) selects that zL + up(zH) head. head_reads_l=1 at h_scale=1 is
    the control for a multi-scale run: same head, only the scale of H differs."""

    def __init__(s, cin=12, d=384, blocks=4, N=2, T=2, full_grad=False, h_scale=1, head_reads_l=None):
        super().__init__(cin, d)
        s.N, s.T, s.full_grad, s.hs = N, T, full_grad, h_scale
        s.head_reads_l = h_scale > 1 if head_reads_l is None else bool(head_reads_l)
        if h_scale > 1 and not s.head_reads_l:
            raise ValueError('h_scale > 1 needs head_reads_l: a coarse zH alone has no per-cell output')
        s.H, s.L = Reasoner(d, blocks), Reasoner(d, blocks)

    def init_state(s, B, H, W, mask=None):
        mH = None if mask is None else down_mask(mask.reshape(B, 1, H, W).float(), s.hs)
        zH = super().init_state(B, -(-H // s.hs), -(-W // s.hs), mH)[0]
        return [zH, super().init_state(B, H, W, mask)[1]]

    def down(s, z, m=None):                                   # full -> coarse grid (mean over on-board cells of
        return down(z, s.hs, m)                               # each hs x hs patch)

    def up(s, z, H, W):                                       # coarse -> full grid (copy each patch value)
        return up(z, s.hs, H, W)

    def segment(s, state, x, mask=None):
        """mask: the board's cells (see models_common); default: read from x. Blocks keep every state 0 off it."""
        zH, zL = state
        H, W = x.shape[-2:]
        m = input_mask(x, mask)
        mH = down_mask(m, s.hs)
        xe = s.embed(x)
        k = s.T if s.full_grad else 1                           # L-steps of the last cycle that get gradients
        with torch.no_grad():
            for i in range(s.N * s.T - k):
                zL = s.L(zL, s.up(zH, H, W) + xe, m)
                if (i + 1) % s.T == 0:
                    zH = s.H(zH, s.down(zL, m), mH)
        for _ in range(k):
            zL = s.L(zL, s.up(zH, H, W) + xe, m)
        zH = s.H(zH, s.down(zL, m), mH)
        return [zH, zL], s.head(s.readout([zH, zL])).squeeze(1)

    def readout(s, state):
        zH, zL = state
        return zL + s.up(zH, *zL.shape[-2:]) if s.head_reads_l else zH


_NO_PROP = dict(iters=None, iters_min=None, grad_iters=None)
_NO_MS_HRM = dict(h_scale=None, head_reads_l=None)          # multi-scale HRM keys (strategy 3)
_NO_MS_TRM = dict(z_scale=None, y_input=None)               # multi-scale TRM keys (strategy 4)
DEFAULTS = {'hrm': dict(d=384, blocks=4, N=2, T=2, n=None, h_scale=1, head_reads_l=None, **_NO_PROP,
                        **_NO_MS_TRM),  # ~22.5M params
            'trm': dict(d=736, blocks=2, N=None, T=2, n=3, z_scale=1, y_input=None, **_NO_PROP,
                        **_NO_MS_HRM),  # ~20.6M params
            'ff': dict(d=192, blocks=8, N=None, T=None, n=None, **_NO_PROP, **_NO_MS_HRM, **_NO_MS_TRM),  # ~5.7M
            'prop': dict(d=128, blocks=1, N=None, T=None, n=None, iters=30, iters_min=10, grad_iters=0,
                         **_NO_MS_HRM, **_NO_MS_TRM)}  # ~0.34M


def build(cfg):
    if cfg['arch'] == 'ff':
        return FF(cfg['cin'], cfg['d'], cfg['blocks'])
    if cfg['arch'] == 'prop':
        return Prop(cfg['cin'], cfg['d'], cfg['blocks'], cfg['iters'], cfg['iters_min'], cfg['grad_iters'])
    if cfg['arch'] == 'hrm':
        return HRM(cfg['cin'], cfg['d'], cfg['blocks'], cfg['N'], cfg['T'], cfg.get('full_grad', False),
                   cfg.get('h_scale') or 1, cfg.get('head_reads_l'))
    return TRM(cfg['cin'], cfg['d'], cfg['blocks'], cfg['T'], cfg['n'], cfg.get('z_scale') or 1, cfg.get('y_input'))


def autocast(amp):
    return torch.autocast('cuda', dtype=torch.float16) if amp else contextlib.nullcontext()


# ============================================================================ evaluation
def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


@torch.no_grad()
def play(model, W, H, M, n_games, tlimit, S, thr, dev, amp, chunk_cells=200_000, carry=True,
         opt_steps=0, opt_lr=0.01, opt_beta=0.1, search=None):
    """Play up to n_games (stops early after tlimit seconds). Returns win rate, 95% CI, mean progress, and how many
    moves were forced guesses (no cell below thr) and how many games were lost on one.
    opt_steps > 0: before acting, refine each move's logits by latent optimization against the rule energy (refine).
    search = dict(value=ValueHead, k, n, rounds): choose forced guesses by search_pick over dreamed boards."""
    wins = played = guesses = guess_deaths = 0
    cin = model.embed.in_channels
    progress = 0.0
    t0 = time.time()
    chunk = max(1, chunk_cells // (W * H))
    while played < n_games and time.time() - t0 < tlimit:
        B = min(chunk, n_games - played)
        mines, counts = new_boards(B, W, H, M, dev)
        rev = first_click(mines, counts)
        sa, sb = model.init_state(B, H, W)
        alive = torch.ones(B, dtype=torch.bool, device=dev)
        won = (~rev & ~mines).sum((1, 2)) == 0
        for _ in range(W * H):
            idx = (alive & ~won).nonzero().squeeze(1)
            if idx.numel() == 0:
                break
            r, mi, c = rev[idx], mines[idx], counts[idx]
            st = [sa[idx], sb[idx]] if carry else model.init_state(len(idx), H, W)
            x = enc(cin, r, c, M)
            with autocast(amp):
                for si in range(S):
                    if si == S - 1:
                        st_pre = st                           # input of the last segment: dreams start from here
                    st, logits = model.segment(st, x)
            sa[idx], sb[idx] = st[0].to(sa.dtype), st[1].to(sb.dtype)   # carried state = the network's own
            if opt_steps > 0:
                logits = refine(model, st, r, c, M, opt_steps, opt_lr, opt_beta)
            pr = torch.sigmoid(logits.float())
            click = policy_clicks(pr, r, thr)
            forced = ~((pr < thr) & ~r).any((1, 2))
            if search is not None and forced.any():
                fi = forced.nonzero().squeeze(1)
                g = max(1, chunk_cells // (W * H * search['k'] * search['n']))
                for j in range(0, len(fi), g):
                    b = fi[j:j + g]
                    pick = search_pick(model, search['value'], [st_pre[0][b], st_pre[1][b]], [st[0][b], st[1][b]],
                                       pr[b], r[b], c[b], M, S, search['k'], search['n'], search['rounds'], amp)
                    one = torch.zeros(len(b), W * H, dtype=torch.bool, device=dev)
                    one.scatter_(1, pick[:, None], True)
                    click[b] = one.view(len(b), H, W)
            hit = (click & mi).any((1, 2))
            guesses += int(forced.sum())
            guess_deaths += int((hit & forced).sum())
            nr = flood(r | (click & ~mi), mi, c)
            rev[idx] = nr
            alive[idx[hit]] = False
            won[idx] = ((~nr & ~mi).sum((1, 2)) == 0) & ~hit
        progress += float(((rev & ~mines).sum((1, 2)).float() / (W * H - M)).sum())
        wins += int((won & alive).sum())
        played += B
    return dict(wins=wins, games=played, win_rate=wins / max(played, 1), ci95=wilson(wins, played),
                progress=progress / max(played, 1), guesses=guesses, guess_deaths=guess_deaths,
                seconds=round(time.time() - t0, 1))


def fmt(name, r):
    lo, hi = r['ci95']
    return (f"{name:24s} win {r['wins']:5d}/{r['games']:<5d} = {100 * r['win_rate']:5.1f}%  "
            f"(95% CI {100 * lo:4.1f}-{100 * hi:4.1f})  progress {100 * r['progress']:5.1f}%  [{r['seconds']:.0f}s]"
            + (f"  lost on a guess {r['guess_deaths']}/{r['games'] - r['wins']}" if 'guess_deaths' in r else ''))


# ============================================================================ training
TRAIN_SPECS = [  # (W, H, M, boards per batch, max oracle clicks per move, sampling weight)
    (8, 8, 10, 256, 1, .15), (9, 9, 10, 200, 1, .10), (16, 16, 40, 64, 2, .20),
    (15, 13, 40, 80, 2, .15), (30, 16, 99, 32, 3, .40)]
QUICK = [  # learning-curve evals during training: (name, W, H, M, games, seconds cap)
    ('Beginner 9x9/10', 9, 9, 10, 400, 25), ('Intermediate 16x16/40', 16, 16, 40, 300, 35),
    ('Expert 30x16/99', 30, 16, 99, 200, 45)]
PICK = [('16x16/40', 16, 16, 40, 400, 45), ('30x16/99', 30, 16, 99, 300, 75)]   # EMA-vs-live weight selection
FINAL = [
    ('Beginner 8x8/10', 8, 8, 10, 3000, 90), ('Beginner 9x9/10', 9, 9, 10, 3000, 90),
    ('Intermediate 16x16/40', 16, 16, 40, 2000, 200), ('Intermediate 15x13/40', 15, 13, 40, 2000, 150),
    ('Expert 30x16/99', 30, 16, 99, 1500, 360),
    ('Dense 16x16/50', 16, 16, 50, 1000, 90), ('Expert-lite 30x16/80', 30, 16, 80, 1000, 90),
    ('Large 24x24/90', 24, 24, 90, 1000, 90)]
TTC = [  # test-time variants (more segments per move / stricter reveal threshold), not scaled by --eval_scale
    ('Intermediate 16x16/40', 16, 16, 40, 1000, 120), ('Intermediate 15x13/40', 15, 13, 40, 1000, 90),
    ('Expert 30x16/99', 30, 16, 99, 1000, 240)]


class Pool:
    """A batch of in-progress games of one size. A fraction p_agent of games is driven by the agent's own policy
    (on-policy states), the rest by an oracle making random safe, mostly frontier, clicks. Labels are the true mine
    positions either way.

    Without recover, an agent game ends when it clicks a mine. With recover (DAgger-style), the mine is not revealed,
    the game goes on from the position just before the mistake, the oracle makes that move's progress instead, and
    the mistaken cells are kept in s.mistake so the loss can weight them. Only games with no mistakes count as wins."""

    def __init__(s, W, H, M, B, clicks, model, dev, p_agent, recover=False):
        s.W, s.H, s.M, s.B, s.clicks, s.dev, s.p_agent, s.recover = W, H, M, B, clicks, dev, p_agent, recover
        s.mines, s.counts = new_boards(B, W, H, M, dev)
        s.rev = first_click(s.mines, s.counts)
        s.agent = torch.rand(B, device=dev) < p_agent
        s.dirty = torch.zeros(B, dtype=torch.bool, device=dev)      # game had a mistake (recover mode)
        s.mistake = torch.zeros_like(s.mines)                       # mines the agent clicked this move
        s.state = model.init_state(B, H, W)
        s.pm, s.wins, s.losses = None, 0, 0
        s.vf = s.vlen = s.replay = None                             # critic: per-game feature history (strategy 7)

    def record(s, f, mask, L=96):
        """Keep this move's critic features for the games in mask (the first L moves of a game)."""
        if s.vf is None:
            s.vf = torch.zeros(s.B, L, f.shape[1], dtype=torch.float16, device=s.dev)
            s.vlen = torch.zeros(s.B, dtype=torch.long, device=s.dev)
        i = (mask & (s.vlen < s.vf.shape[1])).nonzero().squeeze(1)
        s.vf[i, s.vlen[i]] = f[i].to(s.vf.dtype)
        s.vlen[i] += 1

    def flush(s, mask, won):
        """Games in mask are decided: send their recorded positions to the replay buffer, labelled won (1) or not."""
        if s.vf is None or s.replay is None:
            return
        i = (mask & (s.vlen > 0)).nonzero().squeeze(1)
        if i.numel() == 0:
            return
        keep = torch.arange(s.vf.shape[1], device=s.dev)[None] < s.vlen[i, None]
        s.replay.add(s.vf[i][keep], won[i, None].expand_as(keep)[keep])
        s.vlen[i] = 0

    def reset(s, mask, model):
        n = int(mask.sum())
        if n == 0:
            return
        m, c = new_boards(n, s.W, s.H, s.M, s.dev)
        s.mines[mask], s.counts[mask], s.rev[mask] = m, c, first_click(m, c)
        s.agent[mask] = torch.rand(n, device=s.dev) < s.p_agent
        s.dirty[mask] = False
        a, b = model.init_state(n, s.H, s.W)
        s.state[0][mask], s.state[1][mask] = a.to(s.state[0].dtype), b.to(s.state[1].dtype)

    def advance(s, model, thr):
        lost = torch.zeros(s.B, dtype=torch.bool, device=s.dev)
        s.mistake = torch.zeros_like(s.mines)
        if s.pm is not None:                                  # agent-driven games follow the current policy
            click = policy_clicks(s.pm, s.rev, thr) & s.agent[:, None, None]
            s.mistake = click & s.mines
            lost = s.mistake.any((1, 2))
            s.rev = flood(s.rev | (click & ~s.mines), s.mines, s.counts)
        oracle = ~s.agent
        if s.recover:                                         # keep playing past the mistake; the oracle moves
            oracle = oracle | lost                            # this turn so the game can't stall on the same mine
            s.dirty |= lost
        for _ in range(int(torch.randint(1, s.clicks + 1, (1,)))):
            safe = ~s.rev & ~s.mines
            front = frontier(s.rev) & safe
            use_front = (torch.rand(s.B, device=s.dev) < 0.85) & front.any((1, 2))
            cand = torch.where(use_front[:, None, None], front, safe) & oracle[:, None, None]
            pick = (torch.rand(s.B, s.H, s.W, device=s.dev) * cand).view(s.B, -1).argmax(1)
            click = torch.zeros(s.B, s.H * s.W, dtype=torch.bool, device=s.dev)
            click.scatter_(1, pick[:, None], True)
            s.rev = flood(s.rev | (click.view_as(cand) & cand), s.mines, s.counts)
        done = (~s.rev & ~s.mines).sum((1, 2)) == 0          # every safe cell is open
        won = done & ~lost
        s.losses += int(lost.sum())                           # recover: number of mistakes, not of ended games
        if s.recover:                                         # a board finished in a turn with a mistake must still
            s.wins += int((won & s.agent & ~s.dirty).sum())   # reset, or only mines remain and the agent clicks one
            s.flush(lost, torch.zeros_like(lost))             # a mistake: no clean win (no more records after it)
            s.flush(done, won & ~s.dirty)
            s.reset(done, model)                              # every turn forever (dirty already marks it unclean)
        else:
            s.wins += int((won & s.agent).sum())
            s.flush(won | lost, won)
            s.reset(won | lost, model)


MIN_SCALE = 2.0 ** -14   # floor of the fp16 loss scale: far above 0, but below what any model needs (prop runs near 8)
MAX_SKIPS = 40           # this many skipped updates in a row = training is stuck (a fresh run skips a handful at most)


def make_scaler(amp):
    try:
        return torch.amp.GradScaler('cuda', enabled=amp)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=amp)


def train(a):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    amp = dev == 'cuda'
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    name = a.name or a.arch                                   # output files: {name}.pt, log_{name}.txt, results_{name}.json
    state_path = os.path.join(a.out, f'{name}_state.pt')    # full training state (for --resume after an interruption)
    resuming = a.resume and os.path.exists(state_path)
    logf = open(os.path.join(a.out, f'log_{name}.txt'), 'a' if resuming else 'w')

    def log(m):
        print(m, flush=True)
        logf.write(m + '\n')
        logf.flush()

    # model config and starting weights: resume state > --init checkpoint (new training phase) > fresh from the arguments
    stt = torch.load(state_path, map_location='cpu', weights_only=True) if resuming else None
    ck0 = torch.load(a.init, map_location='cpu', weights_only=True) if a.init and not resuming else None
    if stt is not None:
        cfg, prev = stt['cfg'], stt['prev']
    elif ck0 is not None:
        cfg = ck0['cfg']
        if cfg['arch'] == 'hrm' and a.h_scale is not None and a.h_scale != (cfg.get('h_scale') or 1):
            raise SystemExit(f"--h_scale {a.h_scale} changes the architecture of {a.init}; train it from scratch")
        if cfg['arch'] == 'hrm' and a.head_reads_l is not None:   # adds no weights, so it can change when warm-starting
            cfg = dict(cfg, head_reads_l=a.head_reads_l)
        if cfg['arch'] == 'trm' and a.z_scale is not None and a.z_scale != (cfg.get('z_scale') or 1):
            raise SystemExit(f"--z_scale {a.z_scale} changes the architecture of {a.init}; train it from scratch")
        if cfg['arch'] == 'trm' and a.y_input is not None:   # adds no weights, so it can change when warm-starting
            cfg = dict(cfg, y_input=a.y_input)
        prev = dict(updates=ck0['meta']['updates'], minutes=ck0['meta']['train_minutes'], init=a.init,
                    rate=ck0['meta']['updates'] / max(ck0['meta']['train_minutes'], 1e-9))   # updates/min, first phase
    else:
        cfg = dict(arch=a.arch, cin=12)
        for k, v in DEFAULTS[a.arch].items():
            cfg[k] = getattr(a, k) if getattr(a, k) is not None else v
        prev = dict(updates=0, minutes=0.0, init=None, rate=None)
    if stt is None and a.full_grad and cfg['arch'] == 'hrm':  # a training choice: also allowed when warm-starting
        cfg = dict(cfg, full_grad=True)
    elif a.full_grad:
        log('note: --full_grad ignored: ' + ('resuming keeps the saved settings' if stt is not None else
                                            'TRM already backpropagates through its whole last recursion'
                                            if cfg['arch'] == 'trm' else 'for prop use --grad_iters'
                                            if cfg['arch'] == 'prop' else 'the feed-forward net has no recursion'))
    if stt is None and a.dream_weight > 0 and cfg['cin'] == 12:   # dreaming needs the two hypothesis channels
        cfg = dict(cfg, cin=14)
    cin = cfg['cin']
    cl = torch.channels_last if amp else torch.contiguous_format
    model = build(cfg)
    if stt is not None:
        model.load_state_dict(stt['model'])
    elif ck0 is not None:
        load_weights(model, ck0[a.init_weights or ck0.get('use', 'ema')])
    model = model.to(dev).to(memory_format=cl)
    ema = copy.deepcopy(model).requires_grad_(False)
    mp, ep = list(model.parameters()), list(ema.parameters())
    nparams = sum(p.numel() for p in mp)
    opt = torch.optim.AdamW(mp, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    scaler = make_scaler(amp)
    gpu = torch.cuda.get_device_name(0) if amp else 'cpu'
    budget = a.minutes * 60
    by_upd = a.eval_every_updates > 0                         # learning-curve points every N updates, else every N minutes
    step_eval = a.eval_every_updates if by_upd else a.eval_every * 60
    next_eval = step_eval if step_eval > 0 else float('inf')
    energy_ema = dream_ema = value_ema = None
    vhead = vopt = replay = None
    if a.value:                                               # strategy 7: the critic
        if a.p_agent <= 0:
            raise SystemExit('--value learns from the agent\'s own games: set --p_agent > 0')
        vhead = ValueHead(cfg['d']).to(dev)
        src = stt if stt is not None else ck0
        if src is not None and src.get('value'):
            vhead.load_state_dict(src['value'])
        vopt = torch.optim.AdamW(vhead.parameters(), lr=a.value_lr, weight_decay=0.01)
        if stt is not None and stt.get('vopt'):
            vopt.load_state_dict(stt['vopt'])
        replay = ValueReplay(a.value_buffer, 2 * cfg['d'] + 2, dev)
    t_train, it, upd, loss_ema, curve, final, ttc = 0.0, 0, 0, None, list(ck0.get('curve', [])) if ck0 else [], {}, []
    best_score, rollbacks, bad_batches, skips, skips_in_row = -1.0, 0, 0, 0, 0
    if stt is not None:
        ema.load_state_dict(stt['ema'])
        opt.load_state_dict(stt['opt'])
        scaler.load_state_dict(stt['scaler'])
        t_train, it, upd, curve, next_eval = stt['t_train'], stt['it'], stt['upd'], stt['curve'], stt['next_eval']
        best_score, rollbacks = stt.get('best_score', -1.0), stt.get('rollbacks', 0)
    plan = f"{a.updates:,} updates" if a.updates > 0 else f"{a.minutes} min"
    log(f"{name}: {cfg['arch'].upper()} cfg {cfg}  params {nparams:,}  device {gpu}  budget {plan}  "
        f"segments {a.segments}  lr {a.lr}" + (f"  | starting from {prev['init']} ({prev['updates']:,} updates)"
                                               if prev['init'] else '')
        + (f"  | RESUMED at {upd:,} updates" if stt is not None else ''))

    def make_pool(i):                                         # a fresh batch of games of TRAIN_SPECS[i]'s size
        W, H, M, B, k, _ = TRAIN_SPECS[i]
        q = Pool(W, H, M, max(1, int(B * a.batch_scale)), k, model, dev, a.p_agent, a.recover)
        q.replay = replay
        return q

    pools = [make_pool(i) for i in range(len(TRAIN_SPECS))]
    probs = torch.tensor([s[-1] for s in TRAIN_SPECS])
    sd = lambda net, dt: {k: v.detach().to(dt).cpu().contiguous() for k, v in net.state_dict().items()}

    # NaN guard. On December 21 TRM's weights all became NaN after 88k updates and it trained on them for hours,
    # overwriting its last good checkpoint. Every --guard_every iterations, and after any
    # non-finite loss, check the weights: if they are finite, remember them; if not, restore the last good copy,
    # restart the games in progress (their carried latent states may be NaN too) and log it.
    guarded = [model, ema] + ([vhead] if vhead is not None else [])
    guarded_opts = [opt] + ([vopt] if vopt is not None else [])

    def weights_finite():
        return bool(torch.stack([torch.isfinite(t).all() for n in guarded for t in n.state_dict().values()
                                 if t.is_floating_point()]).all())

    def snapshot():                                           # deep copies: optimizers load state tensors without copying
        return dict(nets=[copy.deepcopy(n.state_dict()) for n in guarded],
                    opts=[copy.deepcopy(o.state_dict()) for o in guarded_opts],
                    scaler=copy.deepcopy(scaler.state_dict()), upd=upd)

    def restore(snap):
        for n, s_ in zip(guarded, snap['nets']):
            n.load_state_dict(s_)
        for o, s_ in zip(guarded_opts, snap['opts']):
            o.load_state_dict(copy.deepcopy(s_))
        scaler.load_state_dict(snap['scaler'])

    def guard(bad_pool=None, stuck=False):
        """Check the weights. bad_pool: index of the pool whose batch just gave a non-finite loss. stuck: the last
        MAX_SKIPS updates were all skipped, so roll back even if the weights are finite (they overflow fp16)."""
        nonlocal good, rollbacks, bad_batches, pools, skips_in_row
        finite = weights_finite()
        if finite and not stuck:
            if bad_pool is None:
                good = snapshot()
            else:                                             # the scaler skipped that step; this pool's games may
                bad_batches += 1                              # carry NaN latent states, so start them afresh
                pools[bad_pool] = make_pool(bad_pool)
                q = pools[bad_pool]
                log(f"  [guard] non-finite loss at update {upd} (weights still finite): restarted the "
                    f"{q.W}x{q.H} games ({bad_batches} so far)")
            return
        rollbacks += 1
        skips_in_row = 0
        restore(good)
        pools = [make_pool(i) for i in range(len(pools))]
        if replay is not None:                                # it may hold NaN features from the broken weights
            replay.n = replay.i = 0
        log(f"  [guard] {'UPDATES KEEP OVERFLOWING' if finite else 'NON-FINITE WEIGHTS'} at update {upd}: rolled back to update {good['upd']} "
            f"and restarted all games (rollback {rollbacks} of at most {a.max_rollbacks})")
        if rollbacks > a.max_rollbacks:
            raise SystemExit(f'{name}: training broke down {rollbacks} times; stopping. The last saved '
                             f'checkpoints ({name}.pt, {name}_best.pt) predate the failures.')

    if not weights_finite():
        raise SystemExit('the starting weights are not finite (NaN or inf): nothing to train from')
    good = snapshot()

    def progress():                                           # fraction of this phase's budget used
        return min(upd / a.updates, 1.0) if a.updates > 0 else min(t_train / budget, 1.0)

    def meta(use, partial):
        return dict(name=name, arch=cfg['arch'], params=nparams, train_minutes=round(prev['minutes'] + t_train / 60, 2),
                    iters=it, updates=prev['updates'] + upd, phase_updates=upd, phase_minutes=round(t_train / 60, 2),
                    init_from=prev['init'], prev_updates=prev['updates'], prev_minutes=prev['minutes'],
                    ref_rate=prev['rate'], device=gpu, segments=a.segments, thr=a.thr, lr=a.lr, ema=a.ema,
                    p_agent=a.p_agent, warm_segments=a.warm_segments, recover=a.recover,
                    mistake_weight=a.mistake_weight, consistency_weight=a.consistency_weight,
                    consistency_ramp=a.consistency_ramp, dream_weight=a.dream_weight, cond_p=a.cond_p,
                    value=a.value, weights=use, partial=partial, cfg=cfg)

    def atomic_save(obj, path):                               # never leave a half-written file if the machine stops
        torch.save(obj, path + '.tmp')
        os.replace(path + '.tmp', path)

    def save(use, partial):                                   # checkpoint + results so far (survives a later crash)
        extra = dict(value=sd(vhead, torch.float32)) if vhead is not None else {}
        atomic_save(dict(cfg=cfg, ema=sd(ema, torch.float32), raw=sd(model, torch.float16), use=use, S=a.segments,
                         thr=a.thr, meta=meta(use, partial), curve=curve, **extra), os.path.join(a.out, f'{name}.pt'))
        if partial:                                           # (the critic's replay buffer is not saved: it refills)
            atomic_save(dict(cfg=cfg, prev=prev, model=sd(model, torch.float32), ema=sd(ema, torch.float32),
                             opt=opt.state_dict(), scaler=scaler.state_dict(), t_train=t_train, it=it, upd=upd,
                             curve=curve, next_eval=next_eval, best_score=best_score, rollbacks=rollbacks, **extra,
                             **(dict(vopt=vopt.state_dict()) if vopt is not None else {})), state_path)
        dump(use, partial)

    def dump(use, partial):
        json.dump(dict(meta=meta(use, partial), final=final, curve=curve, ttc=ttc),
                  open(os.path.join(a.out, f'results_{name}.json'), 'w'), indent=2)

    torch.backends.cudnn.benchmark = amp
    while progress() < 1.0:
        t0 = time.time()
        pi = int(torch.multinomial(probs, 1))
        p = pools[pi]
        p.advance(model, a.thr)
        x = enc(cin, p.rev, p.counts, p.M).contiguous(memory_format=cl)
        w = (~p.rev).float() * (0.25 + 0.75 * frontier(p.rev).float())   # frontier cells weigh 4x interior ones
        if a.recover and a.mistake_weight > 0:                # the agent's own mistakes weigh extra
            w = w + a.mistake_weight * p.mistake.float()
        tgt = p.mines.float()
        st = p.state
        if a.warm_segments > 0:                               # a random number of extra passes without gradients, so
            m = int(torch.randint(0, a.warm_segments + 1, (1,)))   # the model learns to improve any state it is handed
            if m:
                with torch.no_grad(), autocast(amp):
                    for _ in range(m):
                        st, _ = model.segment(st, x)
        for si in range(a.segments):                         # deep supervision: one optimizer step per segment
            frac = progress()
            lr = a.lr * min(1.0, (upd + 1) / a.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
            for g in opt.param_groups:
                g['lr'] = lr
            st_in = [st[0].detach(), st[1].detach()]
            with autocast(amp):
                st, logits = model.segment(st_in, x)
            bce = (F.binary_cross_entropy_with_logits(logits.float(), tgt, reduction='none') * w).sum() / w.sum()
            loss = bce
            if a.consistency_weight > 0:                      # strategy 6: make the network itself respect the rules
                energy = rule_energy(torch.sigmoid(logits.float()), p.rev, p.counts, p.M)[0].mean()
                ramp = min(1.0, (upd + 1) / a.consistency_ramp) if a.consistency_ramp > 0 else 1.0
                loss = bce + a.consistency_weight * ramp * energy   # ramped in: far from calibration the energy is
                                                                   # O(10-100) and would swamp the BCE early on
            if a.dream_weight > 0 and si == a.segments - 1:  # strategy 7: P(mine | board, hypothesised cells), from
                sel, hm, hs = hypotheses(p.rev, p.mines, a.cond_p)   # the same state as play-time dreams start from
                if len(sel):
                    xc = enc(cin, p.rev[sel], p.counts[sel], p.M, (hm, hs)).contiguous(memory_format=cl)
                    with autocast(amp):
                        _, lc = model.segment([st_in[0][sel], st_in[1][sel]], xc)
                    wc = w[sel] * ~(hm | hs)                  # loss only on the cells it was not told
                    dbce = (F.binary_cross_entropy_with_logits(lc.float(), tgt[sel], reduction='none') * wc).sum() \
                        / wc.sum().clamp(min=1e-6)
                    loss = loss + a.dream_weight * dbce
                    dream_ema = dbce.item() if dream_ema is None else 0.98 * dream_ema + 0.02 * dbce.item()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gnorm = torch.nn.utils.clip_grad_norm_(mp, 1.0)
            if math.isfinite(gnorm.item()):                   # the scaler's own check runs before it divides by the
                scaler.step(opt)                              # scale, so at scale 0 it lets 0 * inf = NaN through
                skips_in_row = 0
            else:
                skips, skips_in_row = skips + 1, skips_in_row + 1
            scaler.update()
            if scaler.is_enabled() and scaler.get_scale() < MIN_SCALE: # each skipped step halves the scale: keep it off 0
                scaler.update(MIN_SCALE)
            with torch.no_grad():                             # EMA of weights
                d = min(a.ema, (1 + upd) / (10 + upd))
                torch._foreach_mul_(ep, d)
                torch._foreach_add_(ep, mp, alpha=1 - d)
            upd += 1
        p.state = [st[0].detach(), st[1].detach()]           # carry the latent state to this game's next move
        if vhead is not None:                                 # critic: record agent positions, learn from finished games
            p.record(value_features(model.readout(st).detach(), p.rev, p.M), p.agent & ~p.dirty)
            if replay.n >= a.value_batch:
                f_, y_ = replay.sample(a.value_batch)
                vl = F.binary_cross_entropy_with_logits(vhead(f_), y_)
                vopt.zero_grad(set_to_none=True)
                vl.backward()
                vopt.step()
                value_ema = vl.item() if value_ema is None else 0.98 * value_ema + 0.02 * vl.item()
        p.pm = torch.sigmoid(logits.detach().float())
        it += 1
        l = bce.item()                                        # logged loss stays the BCE, comparable across runs
        bad = not math.isfinite(l)
        if skips_in_row >= MAX_SKIPS:                         # nothing is being learned any more
            guard(stuck=True)
        elif bad or (a.guard_every > 0 and it % a.guard_every == 0 and skips_in_row == 0):
            guard(pi if bad else None)
        if math.isfinite(l):                                  # one NaN batch must not poison the running average
            loss_ema = l if loss_ema is None else 0.98 * loss_ema + 0.02 * l
        if a.consistency_weight > 0:
            e_ = energy.item()
            if math.isfinite(e_):
                energy_ema = e_ if energy_ema is None else 0.98 * energy_ema + 0.02 * e_
        t_train += time.time() - t0
        if it % a.log_every == 0:
            if a.p_agent <= 0:
                agent = ''
            elif a.recover:                                   # games don't end on a mine: report clean wins, mistakes
                agent = '  on-policy clean wins/mistakes ' + '  '.join(f"{q.W}x{q.H}:{q.wins}/{q.losses}" for q in pools)
            else:
                agent = '  on-policy win ' + '  '.join(
                    f"{q.W}x{q.H}:{q.wins / max(q.wins + q.losses, 1):.2f}({q.wins + q.losses})" for q in pools)
            for q in pools:
                q.wins = q.losses = 0
            log(f"t {t_train / 60:6.2f}m  it {it:6d}  upd {upd:6d}  lr {lr:.2e}  loss {math.nan if loss_ema is None else loss_ema:.4f}  "
                + (f"energy {energy_ema:.4f}  " if energy_ema is not None else '')
                + (f"dream {dream_ema:.4f}  " if dream_ema is not None else '')
                + ('' if replay is None else f"value {value_ema:.4f} (buffer {replay.n})  " if value_ema is not None
                   else f"value - (buffer {replay.n}, training starts at {a.value_batch})  ") +
                f"{it / max(t_train, 1e-9):.2f} it/s  ({100 * progress():.1f}% of budget){agent}")
        if (upd if by_upd else t_train) >= next_eval and progress() < 1.0:   # learning-curve point (not training time)
            guard()                                           # never evaluate or save broken weights
            torch.backends.cudnn.benchmark = False             # live weights: EMA lag would penalise the slower model
            pt = dict(train_min=round(prev['minutes'] + t_train / 60, 2), updates=prev['updates'] + upd, iters=it,
                      phase=2 if prev['init'] else 1)
            for bname, W, H, M, n, cap in QUICK:
                r = play(model, W, H, M, max(1, int(n * a.eval_scale)), cap * a.eval_scale, a.segments, a.thr, dev, amp)
                pt[bname] = r['win_rate']
                log('  [curve] ' + fmt(bname, r))
            curve.append(pt)
            next_eval += step_eval
            score = sum(pt[bname] for bname, *_ in QUICK) / len(QUICK)
            improved = score > best_score
            best_score = max(best_score, score)
            save('ema', True)
            if improved:                                      # a copy later curve points can't overwrite
                shutil.copyfile(os.path.join(a.out, f'{name}.pt'), os.path.join(a.out, f'{name}_best.pt'))
                log(f"  [curve] best so far (mean win rate {100 * score:.1f}%): saved {name}_best.pt")
            torch.backends.cudnn.benchmark = amp
    torch.backends.cudnn.benchmark = False
    guard()                                                   # the final pick and evaluation get finite weights
    log(f"  [guard] this run: {rollbacks} rollbacks, {bad_batches} non-finite batches, {skips} of {upd} updates skipped "
        f"(a few are normal: the fp16 loss scale probes upwards)")

    log(f"training done: {it} iterations, {upd} updates in {t_train / 60:.1f} min")
    score = {}                                                # keep whichever weights play better: EMA or live
    for tag, net in (('ema', ema), ('raw', model)):
        rs = [play(net, W, H, M, max(1, int(n * a.eval_scale)), cap * a.eval_scale, a.segments, a.thr, dev, amp)
              for _, W, H, M, n, cap in PICK]
        score[tag] = sum(r['win_rate'] + 0.1 * r['progress'] for r in rs) / len(rs)
        log(f"  [pick] {tag} weights: " + '  '.join(f"{n} win {100 * r['win_rate']:.1f}%" for (n, *_), r in zip(PICK, rs)))
    use = 'ema' if score['ema'] >= score['raw'] else 'raw'
    best = ema if use == 'ema' else model
    log(f"  [pick] using {use} weights for the final evaluation")
    save(use, False)
    if os.path.exists(state_path):                            # training finished: the resume state is no longer needed
        os.remove(state_path)
    log(f"saved {os.path.join(a.out, name + '.pt')}")

    for bname, W, H, M, n, cap in FINAL:
        r = play(best, W, H, M, max(1, int(n * a.eval_scale)), cap * a.eval_scale, a.segments, a.thr, dev, amp)
        final[bname] = r
        log(fmt(bname, r))
        dump(use, False)
    if not a.no_ttc:                                          # does more thinking per move, or more caution, help?
        for S2, thr2 in ((2 * a.segments, a.thr), (a.segments, a.thr / 4), (2 * a.segments, a.thr / 4)):
            for bname, W, H, M, n, cap in TTC:
                r = play(best, W, H, M, max(1, int(n * a.ttc_scale)), cap * a.ttc_scale, S2, thr2, dev, amp)
                ttc.append(dict(board=bname, segments=S2, thr=thr2, **r))
                log(f'  [test-time segments={S2} thr={thr2:g}] ' + fmt(bname, r))
                dump(use, False)
    log('done')


# ============================================================================ standalone evaluation of a checkpoint
def evaluate(a):
    dev = a.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    amp = dev.startswith('cuda')
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=True)
    use = a.weights or ck.get('use', 'ema')
    model = build(ck['cfg'])
    load_weights(model, ck[use])
    model = model.to(dev).eval()
    S, thr = a.segments or ck['S'], a.thr or ck['thr']
    search = None
    if a.search:
        if ck['cfg']['cin'] < 14 or 'value' not in ck:
            raise SystemExit('--search needs a checkpoint trained with --dream_weight > 0 and --value')
        vh = ValueHead(ck['cfg']['d'])
        vh.load_state_dict(ck['value'])
        search = dict(value=vh.to(dev).eval(), k=a.search_k, n=a.dreams, rounds=a.dream_rounds)
    m = ck['meta']
    if (a.iters or a.iters_sweep) and ck['cfg']['arch'] != 'prop':
        raise SystemExit('--iters / --iters_sweep apply only to --arch prop checkpoints')
    seg_sweep = [int(v) for v in a.segments_sweep.split(',')] if a.segments_sweep else [S]
    it_sweep = [int(v) for v in a.iters_sweep.split(',')] if a.iters_sweep else [a.iters or getattr(model, 'iters', None)]
    print(f"{m['arch'].upper()} {m['params']:,} params, trained {m['train_minutes']} min / {m['updates']} updates on "
          f"{m['device']}; eval on {dev} with {use} weights, segments {seg_sweep}, thr {thr}, carry {not a.no_carry}, "
          f"seed {a.seed}, opt_steps {a.opt_steps} (lr {a.opt_lr}, beta {a.opt_beta})"
          + (f", iterations {it_sweep}" if m['arch'] == 'prop' else '')
          + (f", search k={a.search_k} dreams={a.dreams} rounds={a.dream_rounds}" if search else ''))
    chunk = a.chunk_cells or (200_000 if amp else 30_000)

    def key(S, k):                                            # results key: only the swept settings appear in it
        parts = ([f'S={S}'] if a.segments_sweep else []) + ([f'it={k}'] if a.iters_sweep else [])
        return ','.join(parts)

    out = {}
    for S in seg_sweep:
        for k in it_sweep:
            if k is not None:
                model.iters = k
            res = out.setdefault(key(S, k), {}) if key(S, k) else out
            for spec in a.boards.split(','):
                W, H, M = (int(v) for v in spec.lower().split('x'))
                torch.manual_seed(a.seed)                     # every setting plays the same boards
                r = play(model, W, H, M, a.games, a.minutes_per_board * 60, S, thr, dev, amp, chunk, not a.no_carry,
                         a.opt_steps, a.opt_lr, a.opt_beta, search)
                res[spec] = r
                print(fmt(f'{W}x{H}/{M}' + (f' {key(S, k)}' if key(S, k) else ''), r), flush=True)
    if a.save:
        json.dump(dict(ckpt=a.ckpt, segments=seg_sweep if a.segments_sweep else S, thr=thr, carry=not a.no_carry,
                       iters=it_sweep if a.iters_sweep else it_sweep[0], seed=a.seed, opt_steps=a.opt_steps,
                       opt_lr=a.opt_lr, opt_beta=a.opt_beta,
                       search=dict(k=a.search_k, dreams=a.dreams, rounds=a.dream_rounds) if search else None,
                       results=out), open(a.save, 'w'), indent=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train')
    t.add_argument('--arch', choices=['hrm', 'trm', 'prop', 'ff'], required=True,
                   help='ff = feed-forward baseline: no recursion, no shared weights, no memory between moves')
    t.add_argument('--name', help='run name used for output files (default: the arch)')
    t.add_argument('--minutes', type=float, default=30, help='training budget (evaluation time not included)')
    t.add_argument('--updates', type=int, default=0, help='training budget in optimizer updates (overrides --minutes)')
    t.add_argument('--init', help='start from this checkpoint (a new training phase with its own LR schedule)')
    t.add_argument('--init_weights', choices=['ema', 'raw'], help='which weights of --init to start from (default: the '
                                                                   'ones that checkpoint used for its final evaluation)')
    t.add_argument('--resume', action='store_true', help='continue from {out}/{name}_state.pt if it exists')
    t.add_argument('--eval_every_updates', type=int, default=0, help='learning-curve point every N updates (overrides '
                                                                     '--eval_every)')
    t.add_argument('--out', default='.')
    t.add_argument('--d', type=int, help='channels (default hrm 384, trm 736)')
    t.add_argument('--blocks', type=int, help='blocks per module (default hrm 4 per H and L, trm 2)')
    t.add_argument('--N', type=int, help='HRM high-level cycles per segment (default 2)')
    t.add_argument('--T', type=int, help='HRM low-level steps per cycle / TRM recursions per segment (default 2)')
    t.add_argument('--h_scale', type=int, help='HRM: run the H module on a grid this many times coarser '
                                                 '(multi-scale HRM; default 1 = original). Train from scratch')
    t.add_argument('--n', type=int, help='TRM latent updates per recursion (default 3; paper uses T=3, n=6)')
    t.add_argument('--iters', type=int, help='prop: iterations of the shared block per segment at play time, and the '
                                             'training maximum (default 30)')
    t.add_argument('--iters_min', type=int, help='prop: training draws iterations uniformly from [iters_min, iters] '
                                                 '(default 10)')
    t.add_argument('--grad_iters', type=int, help='prop: backpropagate through only the last N iterations (default 0 = '
                                                  'all)')
    t.add_argument('--z_scale', type=int, help='TRM: keep the reasoning state z on a grid this many times coarser '
                                                 '(multi-scale TRM; default 1 = original). Train from scratch')
    t.add_argument('--y_input', type=int, choices=[0, 1],
                   help='TRM: also feed the input to the answer-state update (default: 1 when --z_scale > 1, else 0); '
                        'use --z_scale 1 --y_input 1 as the control for a multi-scale run')
    t.add_argument('--segments', type=int, default=2, help='deep-supervision segments per move')
    t.add_argument('--warm_segments', type=int, default=0,
                   help='before the supervised segments of each move, run 0..K extra segments without gradients '
                        '(random K each move), so extra thinking at play time keeps improving the answer')
    t.add_argument('--full_grad', action='store_true',
                   help='HRM: backpropagate through the whole last cycle instead of only the last L and H step')
    t.add_argument('--lr', type=float, default=3e-4)
    t.add_argument('--warmup', type=int, default=200)
    t.add_argument('--ema', type=float, default=0.999)
    t.add_argument('--head_reads_l', type=int, choices=[0, 1],
                   help='HRM: head reads zL + up(zH) instead of zH (default: 1 when --h_scale > 1, else 0); use '
                        '--h_scale 1 --head_reads_l 1 as the control for a multi-scale run')
    t.add_argument('--batch_scale', type=float, default=1.0, help='multiply the boards per batch (lower if OOM)')
    t.add_argument('--p_agent', type=float, default=0.0,
                   help='fraction of training games driven by the agent itself (on-policy); 0 = oracle only, which '
                        'trained better in short CPU tests')
    t.add_argument('--recover', action='store_true',
                   help='agent-driven games continue past a mine click (DAgger-style) instead of ending; use with '
                        '--p_agent, e.g. 0.7 when fine-tuning a trained checkpoint')
    t.add_argument('--mistake_weight', type=float, default=4.0,
                   help='with --recover: extra loss weight on cells where the agent just clicked a mine')
    t.add_argument('--thr', type=float, default=2e-3, help='reveal every cell with P(mine) below this')
    t.add_argument('--eval_every', type=float, default=6.0, help='training minutes between learning-curve evals (0=off)')
    t.add_argument('--eval_scale', type=float, default=1.0, help='scale games and time caps of all evaluations')
    t.add_argument('--no_ttc', action='store_true', help='skip the test-time (segments / threshold) comparison')
    t.add_argument('--ttc_scale', type=float, default=1.0, help='scale games and time caps of the test-time comparison')
    t.add_argument('--log_every', type=int, default=50)
    t.add_argument('--guard_every', type=int, default=100,
                   help='NaN guard: check the weights every N iterations (and after any non-finite loss); keep the '
                        'last finite copy and roll back to it if they break (0 = only after non-finite losses)')
    t.add_argument('--max_rollbacks', type=int, default=20, help='stop the run after this many rollbacks')
    t.add_argument('--seed', type=int, default=0)
    t.add_argument('--consistency_weight', type=float, default=0.0,
                   help='add this times the rule energy (clue sums, mine count) to each segment loss (0 = off). '
                        'The log shows BCE as "loss" and the energy separately')
    t.add_argument('--consistency_ramp', type=int, default=2000,
                   help='ramp the consistency weight linearly from 0 over this many updates (0 = no ramp)')
    t.add_argument('--dream_weight', type=float, default=0.0,
                   help='learn to dream: weight of the loss on P(mine | board, hypothesised cells); > 0 adds the two '
                        'hypothesis input channels (a 12-channel --init checkpoint is extended with zero weights)')
    t.add_argument('--cond_p', type=float, default=0.5, help='share of boards given hypotheses in the dream loss')
    t.add_argument('--value', action='store_true', help='train the critic P(win) on the agent\'s own games '
                                                        '(needs --p_agent > 0)')
    t.add_argument('--value_lr', type=float, default=1e-3)
    t.add_argument('--value_batch', type=int, default=512)
    t.add_argument('--value_buffer', type=int, default=50_000, help='positions kept for training the critic')
    e = sub.add_parser('eval')
    e.add_argument('--ckpt', required=True)
    e.add_argument('--boards', default='8x8x10,9x9x10,16x16x40,15x13x40,30x16x99', help='comma list of WxHxMINES')
    e.add_argument('--games', type=int, default=500)
    e.add_argument('--minutes_per_board', type=float, default=5)
    e.add_argument('--segments', type=int)
    e.add_argument('--segments_sweep', help='comma list of segments per move to compare, e.g. 1,2,4,8,16')
    e.add_argument('--thr', type=float)
    e.add_argument('--device')
    e.add_argument('--chunk_cells', type=int)
    e.add_argument('--weights', choices=['ema', 'raw'], help='default: whichever won the post-training check')
    e.add_argument('--no_carry', action='store_true', help='reset the latent state every move')
    e.add_argument('--save', help='write results JSON here')
    e.add_argument('--seed', type=int, default=0, help='torch seed set before each board, so settings share boards')
    e.add_argument('--iters', type=int, help='prop: iterations of the shared block per segment (default: as trained)')
    e.add_argument('--iters_sweep', help='prop: comma list of iterations to compare on identical boards, e.g. 5,10,30,60')
    e.add_argument('--opt_steps', type=int, default=0, help='latent-optimization steps per move against the rule '
                                                            'energy (0 = off). Holds several fp32 copies of the '
                                                            'state; lower --chunk_cells if CUDA runs out of memory')
    e.add_argument('--opt_lr', type=float, default=0.01, help='initial Adam step size for the latent offset '
                                                            '(halved per board after a rejected step)')
    e.add_argument('--opt_beta', type=float, default=0.1, help='penalty on the mean squared latent offset')
    e.add_argument('--search', action='store_true', help='choose forced guesses by search over dreamed boards scored '
                                                         'by the critic (needs --dream_weight and --value training)')
    e.add_argument('--search_k', type=int, default=4, help='candidate cells per forced guess (the safest ones)')
    e.add_argument('--dreams', type=int, default=8, help='imagined mine layouts per forced guess')
    e.add_argument('--dream_rounds', type=int, default=4, help='passes used to imagine one layout')
    a = ap.parse_args()
    train(a) if a.cmd == 'train' else evaluate(a)


if __name__ == '__main__':
    main()
