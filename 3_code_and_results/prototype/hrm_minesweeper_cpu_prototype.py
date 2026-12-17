"""HRM-Agent for Minesweeper (CPU, time-boxed).

Architecture follows HRM / HRM-Agent (arXiv 2506.21734, 2510.22832):
  * two coupled recurrent modules: fast low-level L (T steps per cycle) and slow high-level H (1 step per cycle), N cycles
  * input injection into L, one-step gradient approximation, deep supervision over S segments
  * latent state z=(zH, zL) is CARRIED across environment steps (HRM-Agent "carry Z")
  * two-layer per-cell action-value head
Blocks are 3x3 conv residual blocks (post-RMSNorm) instead of attention so one model runs on any board size on CPU.

Action values: Q(s, reveal c) is trained with gamma=0 against the hidden board, i.e. the head predicts P(mine at c | obs)
for every cell at once (full-information contextual-bandit target). Policy: reveal every cell with P(mine) < THR, else
reveal the single argmin cell. Rules: first click (corner) is guaranteed not to be a mine.

Usage: python hrm_minesweeper_cpu_prototype.py [TRAIN_SECONDS=240] [EVAL_SCALE=1]
Importing this file has no side effects (no argument parsing, no seeding), so other scripts can reuse HRM().
"""
import math, time, json, sys, os
import torch, torch.nn as nn, torch.nn.functional as F

OUT = os.path.dirname(os.path.abspath(__file__))
KER = torch.ones(1, 1, 3, 3)


# ---------------------------------------------------------------- environment (batched)
def new_boards(B, H, W, M):
    r = torch.rand(B, H * W)
    r[:, 0] = -1.0                                   # first click (0,0) can never be a mine
    mines = torch.zeros(B, H * W, dtype=torch.bool)
    mines.scatter_(1, r.topk(M, dim=1).indices, True)
    mines = mines.view(B, H, W)
    mf = mines.float().unsqueeze(1)
    counts = (F.conv2d(mf, KER, padding=1) - mf).squeeze(1).round().long()
    return mines, counts


def flood(rev, mines, counts):
    zero = (counts == 0) & ~mines
    while True:
        grown = F.max_pool2d((rev & zero).float().unsqueeze(1), 3, 1, 1).squeeze(1) > 0
        nxt = rev | (grown & ~mines)
        if torch.equal(nxt, rev):
            return nxt
        rev = nxt


def first_click(mines, counts):
    rev = torch.zeros_like(mines)
    rev[:, 0, 0] = True
    return flood(rev, mines, counts)


def frontier(rev):
    return (F.max_pool2d(rev.float().unsqueeze(1), 3, 1, 1).squeeze(1) > 0) & ~rev


def encode(rev, counts, M):
    B, H, W = rev.shape
    oh = F.one_hot(counts.clamp(0, 8), 9).permute(0, 3, 1, 2).float() * rev.unsqueeze(1)
    unrev = (~rev).float().unsqueeze(1)
    dens = (M / unrev.sum((2, 3), keepdim=True).clamp(min=1)).expand(B, 1, H, W)
    return torch.cat([oh, unrev, torch.ones(B, 1, H, W), dens], 1)       # 12 channels


# ---------------------------------------------------------------- HRM
class RMSNorm2d(nn.Module):
    def __init__(s, d):
        super().__init__(); s.g = nn.Parameter(torch.ones(1, d, 1, 1))

    def forward(s, x):
        return x * torch.rsqrt(x.pow(2).mean(1, keepdim=True) + 1e-6) * s.g


class Block(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.c1, s.c2, s.n = nn.Conv2d(d, d, 3, padding=1), nn.Conv2d(d, d, 3, padding=1), RMSNorm2d(d)

    def forward(s, x):
        return s.n(x + s.c2(F.gelu(s.c1(x))))


class Reasoner(nn.Module):
    def __init__(s, d, n):
        super().__init__(); s.blocks = nn.ModuleList([Block(d) for _ in range(n)])

    def forward(s, z, inj):
        z = z + inj
        for b in s.blocks:
            z = b(z)
        return z


class HRM(nn.Module):
    def __init__(s, cin=12, d=32, N=2, T=2, nH=1, nL=1):
        super().__init__()
        s.N, s.T = N, T
        s.embed = nn.Conv2d(cin, d, 3, padding=1)
        s.H, s.L = Reasoner(d, nH), Reasoner(d, nL)
        s.head = nn.Sequential(nn.Conv2d(d, d, 1), nn.GELU(), nn.Conv2d(d, 1, 1))
        s.register_buffer('h0', torch.randn(1, d, 1, 1))
        s.register_buffer('l0', torch.randn(1, d, 1, 1))

    def init_z(s, B, H, W):
        return s.h0.expand(B, -1, H, W).clone(), s.l0.expand(B, -1, H, W).clone()

    def segment(s, zH, zL, xe):
        with torch.no_grad():                                   # one-step gradient approximation
            for i in range(s.N * s.T - 1):
                zL = s.L(zL, zH + xe)
                if (i + 1) % s.T == 0:
                    zH = s.H(zH, zL)
        zL = s.L(zL, zH + xe)
        zH = s.H(zH, zL)
        return zH, zL, s.head(zH).squeeze(1)


# ---------------------------------------------------------------- training data: pools of in-progress games
class Pool:
    def __init__(s, H, W, M, B, clicks, model):
        s.H, s.W, s.M, s.B, s.clicks = H, W, M, B, clicks
        s.mines, s.counts = new_boards(B, H, W, M)
        s.rev = first_click(s.mines, s.counts)
        s.zH, s.zL = model.init_z(B, H, W)

    def reset(s, mask, model):
        n = int(mask.sum())
        m, c = new_boards(n, s.H, s.W, s.M)
        s.mines[mask], s.counts[mask], s.rev[mask] = m, c, first_click(m, c)
        h, l = model.init_z(n, s.H, s.W)
        s.zH[mask], s.zL[mask] = h, l

    def advance(s, model):
        for _ in range(int(torch.randint(1, s.clicks + 1, (1,)))):
            safe = ~s.rev & ~s.mines
            done = safe.sum((1, 2)) == 0
            if done.any():
                s.reset(done, model); safe = ~s.rev & ~s.mines
            front = frontier(s.rev) & safe
            use_front = (torch.rand(s.B) < 0.85)[:, None, None] & front.any((1, 2))[:, None, None]
            cand = torch.where(use_front, front, safe)
            pick = (torch.rand(s.B, s.H, s.W) * cand).view(s.B, -1).argmax(1)
            click = torch.zeros(s.B, s.H * s.W, dtype=torch.bool)
            click.scatter_(1, pick[:, None], True)
            s.rev = flood(s.rev | (click.view_as(cand) & cand), s.mines, s.counts)
        done = (~s.rev & ~s.mines).sum((1, 2)) == 0
        if done.any():
            s.reset(done, model)


def train(model, seconds, log):
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, betas=(0.9, 0.95), weight_decay=0.01)
    specs = [(8, 8, 10, 256, 1, .15), (9, 9, 10, 200, 1, .10), (16, 16, 40, 64, 2, .20),
             (13, 15, 40, 80, 2, .15), (16, 30, 99, 32, 3, .40)]
    pools = [Pool(H, W, M, B, k, model) for H, W, M, B, k, _ in specs]
    probs = torch.tensor([p[-1] for p in specs])
    t0, it, ema = time.time(), 0, None
    S = 2
    while (el := time.time() - t0) < seconds:
        lr = 2e-3 * min(1.0, (it + 1) / 50) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * el / seconds)))
        for g in opt.param_groups:
            g['lr'] = lr
        p = pools[int(torch.multinomial(probs, 1))]
        p.advance(model)
        x = encode(p.rev, p.counts, p.M)
        w = (~p.rev).float() * (0.25 + 0.75 * frontier(p.rev).float())
        xe = model.embed(x)
        zH, zL, loss = p.zH, p.zL, 0.0
        for _ in range(S):                                      # deep supervision
            zH, zL, logits = model.segment(zH.detach(), zL.detach(), xe)
            seg = (F.binary_cross_entropy_with_logits(logits, p.mines.float(), reduction='none') * w).sum() / w.sum()
            loss = loss + seg
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        p.zH, p.zL = zH.detach(), zL.detach()                   # carry z to this game's next state
        ema = seg.item() if ema is None else 0.98 * ema + 0.02 * seg.item()
        it += 1
        if it % 100 == 0:
            log(f"it {it:5d}  t {el:6.1f}s  lr {lr:.2e}  loss(final seg, ema) {ema:.4f}")
    return it


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def play(model, H, W, M, n_games, chunk, tlimit, S=2, thr=2e-3, carry=True):
    wins = played = 0
    t0 = time.time()
    while played < n_games and time.time() - t0 < tlimit:
        B = min(chunk, n_games - played)
        mines, counts = new_boards(B, H, W, M)
        rev = first_click(mines, counts)
        zH, zL = model.init_z(B, H, W)
        alive = torch.ones(B, dtype=torch.bool)
        won = (~rev & ~mines).sum((1, 2)) == 0
        for _ in range(H * W):
            act = alive & ~won
            if not act.any():
                break
            idx = act.nonzero().squeeze(1)
            r, mi, c = rev[idx], mines[idx], counts[idx]
            h, l = (zH[idx], zL[idx]) if carry else model.init_z(len(idx), H, W)
            xe = model.embed(encode(r, c, M))
            for _ in range(S):
                h, l, logits = model.segment(h, l, xe)
            zH[idx], zL[idx] = h, l
            pm = torch.sigmoid(logits).masked_fill(r, 2.0)
            click = pm < thr
            click.view(len(idx), -1).scatter_(1, pm.view(len(idx), -1).argmin(1, keepdim=True), True)
            click &= ~r
            hit = (click & mi).any((1, 2))
            nr = flood(r | (click & ~mi), mi, c)
            rev[idx] = nr
            alive[idx[hit]] = False
            won[idx] = ((~nr & ~mi).sum((1, 2)) == 0) & ~hit
        wins += int((won & alive).sum()); played += B
    return wins, played


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


if __name__ == '__main__':
    TRAIN_S = float(sys.argv[1]) if len(sys.argv) > 1 else 240.0
    EVAL_SCALE = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    torch.manual_seed(0)
    logf = open(os.path.join(OUT, 'train_log.txt'), 'w')

    def log(m):
        print(m, flush=True); logf.write(m + '\n'); logf.flush()

    model = HRM()
    log(f"HRM params: {sum(p.numel() for p in model.parameters()):,}  threads {torch.get_num_threads()}  train budget {TRAIN_S}s")
    t0 = time.time()
    iters = train(model, TRAIN_S, log)
    log(f"training done: {iters} iterations in {time.time() - t0:.1f}s")
    torch.save(model.state_dict(), os.path.join(OUT, 'hrm_agent.pt'))

    settings = [('Beginner 8x8/10', 8, 8, 10, 2000, 1000, 12), ('Beginner 9x9/10', 9, 9, 10, 1000, 1000, 10),
                ('Intermediate 16x16/40', 16, 16, 40, 1000, 500, 25), ('Intermediate 15x13/40', 13, 15, 40, 600, 300, 13),
                ('Expert 30x16/99', 16, 30, 99, 600, 300, 50)]
    res = {}
    for name, H, W, M, n, chunk, tl in settings:
        te = time.time()
        k, nplayed = play(model, H, W, M, max(1, int(n * EVAL_SCALE)), chunk, tl * EVAL_SCALE)
        lo, hi = wilson(k, nplayed)
        res[name] = dict(wins=k, games=nplayed, win_rate=k / max(nplayed, 1), ci95=[lo, hi])
        log(f"{name:24s} win {k:5d}/{nplayed:<5d} = {100 * k / max(nplayed, 1):5.1f}%  (95% CI {100 * lo:.1f}-{100 * hi:.1f})  [{time.time() - te:.0f}s]")
    res['_meta'] = dict(train_seconds=TRAIN_S, iterations=iters, params=sum(p.numel() for p in model.parameters()))
    json.dump(res, open(os.path.join(OUT, 'results.json'), 'w'), indent=2)
    log(f"total wall time {time.time() - t0:.0f}s")
