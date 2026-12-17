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
"""
import argparse, contextlib, copy, json, math, os, time
import torch, torch.nn as nn, torch.nn.functional as F


# ============================================================================ environment (batched, any device)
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
    B, H, W = rev.shape
    oh = F.one_hot(counts.clamp(0, 8), 9).permute(0, 3, 1, 2).float() * rev.unsqueeze(1)
    valid = torch.ones_like(rev) if mask is None else mask
    oh = oh * valid[:, None]
    unrev = (valid & ~rev).float().unsqueeze(1)
    total = torch.as_tensor(M, device=rev.device).reshape(-1, 1, 1, 1)
    dens = (total / unrev.sum((2, 3), keepdim=True).clamp(min=1)).expand(B, 1, H, W)
    return torch.cat([oh, unrev, valid[:, None].float(), dens * valid[:, None]], 1)   # 12 channels


def policy_clicks(pm, rev, thr, mask=None):
    """Reveal every cell with P(mine) < thr, plus the single safest cell (so there is always a move)."""
    B = pm.shape[0]
    valid = ~rev if mask is None else mask & ~rev
    pm = pm.masked_fill(~valid, 2.0)
    click = pm < thr
    click.view(B, -1).scatter_(1, pm.reshape(B, -1).argmin(1, keepdim=True), True)
    return click & valid


# ============================================================================ models
class RMSNorm2d(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.g = nn.Parameter(torch.ones(1, d, 1, 1))

    def forward(s, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(1, keepdim=True) + 1e-6) * s.g).to(x.dtype)


class Block(nn.Module):
    """Post-norm residual block: 3x3 conv (+ global-pool bias) -> GELU -> 3x3 conv."""

    def __init__(s, d):
        super().__init__()
        s.c1, s.c2 = nn.Conv2d(d, d, 3, padding=1), nn.Conv2d(d, d, 3, padding=1)
        s.gp = nn.Linear(d, d)
        s.n = RMSNorm2d(d)
        nn.init.zeros_(s.c2.weight)
        nn.init.zeros_(s.c2.bias)

    def forward(s, x, mask=None):
        if mask is None:
            summary = x.mean((2, 3))
        else:
            x = x * mask
            summary = x.sum((2, 3)) / mask.sum((2, 3)).clamp(min=1)
        h = F.gelu(s.c1(x) + s.gp(summary)[:, :, None, None])
        if mask is not None:
            h = h * mask
        result = s.n(x + s.c2(h))
        return result if mask is None else result * mask


class Reasoner(nn.Module):
    """A recurrent module: add the injected input to the state, then run the blocks."""

    def __init__(s, d, n):
        super().__init__()
        s.blocks = nn.ModuleList([Block(d) for _ in range(n)])

    def forward(s, z, inj, mask=None):
        z = z + inj
        for b in s.blocks:
            z = b(z, mask)
        return z


class Core(nn.Module):
    """Shared input embedding, 2-layer per-cell head and fixed initial latent states."""

    def __init__(s, cin, d):
        super().__init__()
        s.embed = nn.Conv2d(cin, d, 3, padding=1)
        s.head = nn.Sequential(nn.Conv2d(d, d, 1), nn.GELU(), nn.Conv2d(d, 1, 1))
        s.register_buffer('init_a', torch.randn(1, d, 1, 1))
        s.register_buffer('init_b', torch.randn(1, d, 1, 1))

    def init_state(s, B, H, W, mask=None):
        states = [s.init_a.expand(B, -1, H, W).clone(), s.init_b.expand(B, -1, H, W).clone()]
        return states if mask is None else [z * mask for z in states]


class HRM(Core):
    """state = (zH, zL). Per segment: N cycles x (T L-steps, then 1 H-step); gradient only through the last L and H step."""

    def __init__(s, cin=12, d=384, blocks=4, N=2, T=2):
        super().__init__(cin, d)
        s.N, s.T = N, T
        s.H, s.L = Reasoner(d, blocks), Reasoner(d, blocks)

    def segment(s, state, x, mask=None):
        zH, zL = state
        if mask is not None:
            zH, zL = zH * mask, zL * mask
            x = x * mask
        xe = s.embed(x)
        if mask is not None:
            xe = xe * mask
        with torch.no_grad():
            for i in range(s.N * s.T - 1):
                zL = s.L(zL, zH + xe, mask)
                if (i + 1) % s.T == 0:
                    zH = s.H(zH, zL, mask)
        zL = s.L(zL, zH + xe, mask)
        zH = s.H(zH, zL, mask)
        return [zH, zL], s.head(zH).squeeze(1)


class TRM(Core):
    """state = (y, z). One shared net; recursion = n latent updates z <- f(z + y + x), then y <- f(y + z)."""

    def __init__(s, cin=12, d=736, blocks=2, T=2, n=3):
        super().__init__(cin, d)
        s.T, s.n = T, n
        s.net = Reasoner(d, blocks)

    def recursion(s, y, z, xe, mask=None):
        for _ in range(s.n):
            z = s.net(z, y + xe, mask)
        return s.net(y, z, mask), z

    def segment(s, state, x, mask=None):
        y, z = state
        if mask is not None:
            y, z = y * mask, z * mask
            x = x * mask
        xe = s.embed(x)
        if mask is not None:
            xe = xe * mask
        with torch.no_grad():
            for _ in range(s.T - 1):
                y, z = s.recursion(y, z, xe, mask)
        y, z = s.recursion(y, z, xe, mask)                    # full backprop through the last recursion
        return [y, z], s.head(y).squeeze(1)


DEFAULTS = {'hrm': dict(d=384, blocks=4, N=2, T=2, n=None),   # ~22.5M params
            'trm': dict(d=736, blocks=2, N=None, T=2, n=3)}  # ~20.6M params


def build(cfg):
    if cfg['arch'] == 'hrm':
        return HRM(cfg['cin'], cfg['d'], cfg['blocks'], cfg['N'], cfg['T'])
    return TRM(cfg['cin'], cfg['d'], cfg['blocks'], cfg['T'], cfg['n'])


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
def play(model, W, H, M, n_games, tlimit, S, thr, dev, amp, chunk_cells=200_000, carry=True):
    """Play up to n_games (stops early after tlimit seconds). Returns win rate, 95% CI and mean progress."""
    wins = played = 0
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
            x = encode(r, c, M)
            with autocast(amp):
                for _ in range(S):
                    st, logits = model.segment(st, x)
            sa[idx], sb[idx] = st[0].to(sa.dtype), st[1].to(sb.dtype)
            click = policy_clicks(torch.sigmoid(logits.float()), r, thr)
            hit = (click & mi).any((1, 2))
            nr = flood(r | (click & ~mi), mi, c)
            rev[idx] = nr
            alive[idx[hit]] = False
            won[idx] = ((~nr & ~mi).sum((1, 2)) == 0) & ~hit
        progress += float(((rev & ~mines).sum((1, 2)).float() / (W * H - M)).sum())
        wins += int((won & alive).sum())
        played += B
    return dict(wins=wins, games=played, win_rate=wins / max(played, 1), ci95=wilson(wins, played),
                progress=progress / max(played, 1), seconds=round(time.time() - t0, 1))


def fmt(name, r):
    lo, hi = r['ci95']
    return (f"{name:24s} win {r['wins']:5d}/{r['games']:<5d} = {100 * r['win_rate']:5.1f}%  "
            f"(95% CI {100 * lo:4.1f}-{100 * hi:4.1f})  progress {100 * r['progress']:5.1f}%  [{r['seconds']:.0f}s]")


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
    (on-policy states; a game ends when it hits a mine), the rest by an oracle making random safe, mostly frontier,
    clicks. Labels are the true mine positions either way."""

    def __init__(s, W, H, M, B, clicks, model, dev, p_agent):
        s.W, s.H, s.M, s.B, s.clicks, s.dev, s.p_agent = W, H, M, B, clicks, dev, p_agent
        s.mines, s.counts = new_boards(B, W, H, M, dev)
        s.rev = first_click(s.mines, s.counts)
        s.agent = torch.rand(B, device=dev) < p_agent
        s.state = model.init_state(B, H, W)
        s.pm, s.wins, s.losses = None, 0, 0

    def reset(s, mask, model):
        n = int(mask.sum())
        if n == 0:
            return
        m, c = new_boards(n, s.W, s.H, s.M, s.dev)
        s.mines[mask], s.counts[mask], s.rev[mask] = m, c, first_click(m, c)
        s.agent[mask] = torch.rand(n, device=s.dev) < s.p_agent
        a, b = model.init_state(n, s.H, s.W)
        s.state[0][mask], s.state[1][mask] = a.to(s.state[0].dtype), b.to(s.state[1].dtype)

    def advance(s, model, thr):
        lost = torch.zeros(s.B, dtype=torch.bool, device=s.dev)
        if s.pm is not None:                                  # agent-driven games follow the current policy
            click = policy_clicks(s.pm, s.rev, thr) & s.agent[:, None, None]
            lost = (click & s.mines).any((1, 2))
            s.rev = flood(s.rev | (click & ~s.mines), s.mines, s.counts)
        oracle = ~s.agent
        for _ in range(int(torch.randint(1, s.clicks + 1, (1,)))):
            safe = ~s.rev & ~s.mines
            front = frontier(s.rev) & safe
            use_front = (torch.rand(s.B, device=s.dev) < 0.85) & front.any((1, 2))
            cand = torch.where(use_front[:, None, None], front, safe) & oracle[:, None, None]
            pick = (torch.rand(s.B, s.H, s.W, device=s.dev) * cand).view(s.B, -1).argmax(1)
            click = torch.zeros(s.B, s.H * s.W, dtype=torch.bool, device=s.dev)
            click.scatter_(1, pick[:, None], True)
            s.rev = flood(s.rev | (click.view_as(cand) & cand), s.mines, s.counts)
        won = ((~s.rev & ~s.mines).sum((1, 2)) == 0) & ~lost
        s.wins += int((won & s.agent).sum())
        s.losses += int(lost.sum())
        s.reset(won | lost, model)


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
        prev = dict(updates=ck0['meta']['updates'], minutes=ck0['meta']['train_minutes'], init=a.init,
                    rate=ck0['meta']['updates'] / max(ck0['meta']['train_minutes'], 1e-9))   # updates/min, first phase
    else:
        cfg = dict(arch=a.arch, cin=12)
        for k, v in DEFAULTS[a.arch].items():
            cfg[k] = getattr(a, k) if getattr(a, k) is not None else v
        prev = dict(updates=0, minutes=0.0, init=None, rate=None)
    cl = torch.channels_last if amp else torch.contiguous_format
    model = build(cfg)
    if stt is not None:
        model.load_state_dict(stt['model'])
    elif ck0 is not None:
        model.load_state_dict({k: v.float() for k, v in ck0[a.init_weights or ck0.get('use', 'ema')].items()})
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
    t_train, it, upd, loss_ema, curve, final, ttc = 0.0, 0, 0, None, list(ck0.get('curve', [])) if ck0 else [], {}, []
    if stt is not None:
        ema.load_state_dict(stt['ema'])
        opt.load_state_dict(stt['opt'])
        scaler.load_state_dict(stt['scaler'])
        t_train, it, upd, curve, next_eval = stt['t_train'], stt['it'], stt['upd'], stt['curve'], stt['next_eval']
    plan = f"{a.updates:,} updates" if a.updates > 0 else f"{a.minutes} min"
    log(f"{name}: {cfg['arch'].upper()} cfg {cfg}  params {nparams:,}  device {gpu}  budget {plan}  "
        f"segments {a.segments}  lr {a.lr}" + (f"  | starting from {prev['init']} ({prev['updates']:,} updates)"
                                               if prev['init'] else '')
        + (f"  | RESUMED at {upd:,} updates" if stt is not None else ''))

    pools = [Pool(W, H, M, max(1, int(B * a.batch_scale)), k, model, dev, a.p_agent)
             for W, H, M, B, k, _ in TRAIN_SPECS]
    probs = torch.tensor([s[-1] for s in TRAIN_SPECS])
    sd = lambda net, dt: {k: v.detach().to(dt).cpu().contiguous() for k, v in net.state_dict().items()}

    def progress():                                           # fraction of this phase's budget used
        return min(upd / a.updates, 1.0) if a.updates > 0 else min(t_train / budget, 1.0)

    def meta(use, partial):
        return dict(name=name, arch=cfg['arch'], params=nparams, train_minutes=round(prev['minutes'] + t_train / 60, 2),
                    iters=it, updates=prev['updates'] + upd, phase_updates=upd, phase_minutes=round(t_train / 60, 2),
                    init_from=prev['init'], prev_updates=prev['updates'], prev_minutes=prev['minutes'],
                    ref_rate=prev['rate'], device=gpu, segments=a.segments, thr=a.thr, lr=a.lr, ema=a.ema,
                    p_agent=a.p_agent, weights=use, partial=partial, cfg=cfg)

    def atomic_save(obj, path):                               # never leave a half-written file if the machine stops
        torch.save(obj, path + '.tmp')
        os.replace(path + '.tmp', path)

    def save(use, partial):                                   # checkpoint + results so far (survives a later crash)
        atomic_save(dict(cfg=cfg, ema=sd(ema, torch.float32), raw=sd(model, torch.float16), use=use, S=a.segments,
                         thr=a.thr, meta=meta(use, partial), curve=curve), os.path.join(a.out, f'{name}.pt'))
        if partial:
            atomic_save(dict(cfg=cfg, prev=prev, model=sd(model, torch.float32), ema=sd(ema, torch.float32),
                             opt=opt.state_dict(), scaler=scaler.state_dict(), t_train=t_train, it=it, upd=upd,
                             curve=curve, next_eval=next_eval), state_path)
        dump(use, partial)

    def dump(use, partial):
        json.dump(dict(meta=meta(use, partial), final=final, curve=curve, ttc=ttc),
                  open(os.path.join(a.out, f'results_{name}.json'), 'w'), indent=2)

    torch.backends.cudnn.benchmark = amp
    while progress() < 1.0:
        t0 = time.time()
        p = pools[int(torch.multinomial(probs, 1))]
        p.advance(model, a.thr)
        x = encode(p.rev, p.counts, p.M).contiguous(memory_format=cl)
        w = (~p.rev).float() * (0.25 + 0.75 * frontier(p.rev).float())   # frontier cells weigh 4x interior ones
        tgt = p.mines.float()
        st = p.state
        for _ in range(a.segments):                           # deep supervision: one optimizer step per segment
            frac = progress()
            lr = a.lr * min(1.0, (upd + 1) / a.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
            for g in opt.param_groups:
                g['lr'] = lr
            with autocast(amp):
                st, logits = model.segment([st[0].detach(), st[1].detach()], x)
            loss = (F.binary_cross_entropy_with_logits(logits.float(), tgt, reduction='none') * w).sum() / w.sum()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(mp, 1.0)
            scaler.step(opt)
            scaler.update()
            with torch.no_grad():                             # EMA of weights
                d = min(a.ema, (1 + upd) / (10 + upd))
                torch._foreach_mul_(ep, d)
                torch._foreach_add_(ep, mp, alpha=1 - d)
            upd += 1
        p.state = [st[0].detach(), st[1].detach()]           # carry the latent state to this game's next move
        p.pm = torch.sigmoid(logits.detach().float())
        it += 1
        l = loss.item()
        loss_ema = l if loss_ema is None else 0.98 * loss_ema + 0.02 * l
        t_train += time.time() - t0
        if it % a.log_every == 0:
            agent = '' if a.p_agent <= 0 else '  on-policy win ' + '  '.join(
                f"{q.W}x{q.H}:{q.wins / max(q.wins + q.losses, 1):.2f}({q.wins + q.losses})" for q in pools)
            for q in pools:
                q.wins = q.losses = 0
            log(f"t {t_train / 60:6.2f}m  it {it:6d}  upd {upd:6d}  lr {lr:.2e}  loss {loss_ema:.4f}  "
                f"{it / max(t_train, 1e-9):.2f} it/s  ({100 * progress():.1f}% of budget){agent}")
        if (upd if by_upd else t_train) >= next_eval and progress() < 1.0:   # learning-curve point (not training time)
            torch.backends.cudnn.benchmark = False             # live weights: EMA lag would penalise the slower model
            pt = dict(train_min=round(prev['minutes'] + t_train / 60, 2), updates=prev['updates'] + upd, iters=it,
                      phase=2 if prev['init'] else 1)
            for bname, W, H, M, n, cap in QUICK:
                r = play(model, W, H, M, max(1, int(n * a.eval_scale)), cap * a.eval_scale, a.segments, a.thr, dev, amp)
                pt[bname] = r['win_rate']
                log('  [curve] ' + fmt(bname, r))
            curve.append(pt)
            next_eval += step_eval
            save('ema', True)
            torch.backends.cudnn.benchmark = amp
    torch.backends.cudnn.benchmark = False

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
    model.load_state_dict({k: v.float() for k, v in ck[use].items()})
    model = model.to(dev).eval()
    S, thr = a.segments or ck['S'], a.thr or ck['thr']
    m = ck['meta']
    print(f"{m['arch'].upper()} {m['params']:,} params, trained {m['train_minutes']} min / {m['updates']} updates on "
          f"{m['device']}; eval on {dev} with {use} weights, segments {S}, thr {thr}, carry {not a.no_carry}")
    chunk = a.chunk_cells or (200_000 if amp else 30_000)
    out = {}
    for spec in a.boards.split(','):
        W, H, M = (int(v) for v in spec.lower().split('x'))
        r = play(model, W, H, M, a.games, a.minutes_per_board * 60, S, thr, dev, amp, chunk, not a.no_carry)
        out[spec] = r
        print(fmt(f'{W}x{H}/{M}', r), flush=True)
    if a.save:
        json.dump(dict(ckpt=a.ckpt, segments=S, thr=thr, carry=not a.no_carry, results=out), open(a.save, 'w'), indent=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train')
    t.add_argument('--arch', choices=['hrm', 'trm'], required=True)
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
    t.add_argument('--n', type=int, help='TRM latent updates per recursion (default 3; paper uses T=3, n=6)')
    t.add_argument('--segments', type=int, default=2, help='deep-supervision segments per move')
    t.add_argument('--lr', type=float, default=3e-4)
    t.add_argument('--warmup', type=int, default=200)
    t.add_argument('--ema', type=float, default=0.999)
    t.add_argument('--batch_scale', type=float, default=1.0, help='multiply the boards per batch (lower if OOM)')
    t.add_argument('--p_agent', type=float, default=0.0,
                   help='fraction of training games driven by the agent itself (on-policy); 0 = oracle only, which '
                        'trained better in short CPU tests')
    t.add_argument('--thr', type=float, default=2e-3, help='reveal every cell with P(mine) below this')
    t.add_argument('--eval_every', type=float, default=6.0, help='training minutes between learning-curve evals (0=off)')
    t.add_argument('--eval_scale', type=float, default=1.0, help='scale games and time caps of all evaluations')
    t.add_argument('--no_ttc', action='store_true', help='skip the test-time (segments / threshold) comparison')
    t.add_argument('--ttc_scale', type=float, default=1.0, help='scale games and time caps of the test-time comparison')
    t.add_argument('--log_every', type=int, default=50)
    t.add_argument('--seed', type=int, default=0)
    e = sub.add_parser('eval')
    e.add_argument('--ckpt', required=True)
    e.add_argument('--boards', default='8x8x10,9x9x10,16x16x40,15x13x40,30x16x99', help='comma list of WxHxMINES')
    e.add_argument('--games', type=int, default=500)
    e.add_argument('--minutes_per_board', type=float, default=5)
    e.add_argument('--segments', type=int)
    e.add_argument('--thr', type=float)
    e.add_argument('--device')
    e.add_argument('--chunk_cells', type=int)
    e.add_argument('--weights', choices=['ema', 'raw'], help='default: whichever won the post-training check')
    e.add_argument('--no_carry', action='store_true', help='reset the latent state every move')
    e.add_argument('--save', help='write results JSON here')
    a = ap.parse_args()
    train(a) if a.cmd == 'train' else evaluate(a)


if __name__ == '__main__':
    main()
