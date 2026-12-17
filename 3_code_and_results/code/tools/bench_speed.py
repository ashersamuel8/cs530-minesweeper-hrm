"""CPU speed benchmark of the trained Minesweeper agents: per-move latency, batched throughput, compute per move,
and moves per game. Usage: python bench_speed.py <out json> [checkpoint dir, default ../checkpoints; the tiny model is read from ../prototype]"""
import importlib.util, json, os, sys, time
import torch, torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # minesweeper_hrm_project/
CODE, PROTO = os.path.join(ROOT, 'code'), os.path.join(ROOT, 'prototype')
OUT = sys.argv[1]
CKPT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, 'checkpoints')
sys.path.insert(0, CODE)
import minesweeper_rm as m
_spec = importlib.util.spec_from_file_location('hrm_proto', os.path.join(PROTO, 'hrm_minesweeper_cpu_prototype.py'))
tiny_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tiny_mod)

torch.manual_seed(0)
BOARDS = {'9x9/10': (9, 9, 10), '16x16/40': (16, 16, 40), '30x16/99': (30, 16, 99)}


class TinyWrap(nn.Module):                                   # first CPU model (41.6K params), older API
    def __init__(s):
        super().__init__()
        s.m = tiny_mod.HRM()
        s.m.load_state_dict(torch.load(f'{PROTO}/hrm_tiny_41k_cpu_3.5min.pt', map_location='cpu', weights_only=True))

    def init_state(s, B, H, W):
        return list(s.m.init_z(B, H, W))

    def segment(s, st, x):
        zH, zL, logits = s.m.segment(st[0], st[1], s.m.embed(x))
        return [zH, zL], logits


def load(path):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    net = m.build(ck['cfg'])
    net.load_state_dict({k: v.float() for k, v in ck[ck.get('use', 'ema')].items()})
    return net.eval()


MODELS = {
    'HRM tiny (41.6K, 3.5 min CPU)': lambda: TinyWrap().eval(),
    'HRM medium (5.7M, 5 h)': lambda: load(f'{CKPT}/hrm_medium_5.7M_kaggle_5h.pt'),
    'HRM large (22.6M, 5 h)': lambda: load(f'{CKPT}/hrm_large_22.6M_kaggle_5h.pt'),
    'TRM (21.2M, 30 min)': lambda: load(f'{CKPT}/trm_21.2M_kaggle_30min.pt'),
}
PLAY = {  # moves-per-game measurement: (games, seconds cap) per board
    'HRM tiny (41.6K, 3.5 min CPU)': {'9x9/10': (1000, 60), '16x16/40': (400, 60), '30x16/99': (200, 90)},
    'HRM medium (5.7M, 5 h)': {'9x9/10': (300, 60), '16x16/40': (100, 120), '30x16/99': (30, 240)},
    'HRM large (22.6M, 5 h)': {'9x9/10': (150, 60), '16x16/40': (40, 150), '30x16/99': (0, 0)},
    'TRM (21.2M, 30 min)': {'9x9/10': (60, 60), '16x16/40': (0, 0), '30x16/99': (0, 0)},
}


def macs_per_move(net, H, W):                                # exact multiply-adds of one move (2 segments), 1 board
    total = [0]

    def hook(mod, inp, out):
        if isinstance(mod, nn.Conv2d):
            total[0] += out.numel() * (mod.in_channels // mod.groups) * mod.kernel_size[0] * mod.kernel_size[1]
        elif isinstance(mod, nn.Linear):
            total[0] += out.numel() * mod.in_features

    hs = [mm.register_forward_hook(hook) for mm in net.modules() if isinstance(mm, (nn.Conv2d, nn.Linear))]
    with torch.no_grad():
        st = net.init_state(1, H, W)
        for _ in range(2):
            st, _ = net.segment(st, torch.zeros(1, 12, H, W))
    for h in hs:
        h.remove()
    return total[0]


@torch.no_grad()
def move_time(net, H, W, B, reps):                           # seconds per move for a batch of B boards
    x = torch.zeros(B, 12, H, W)
    x[:, 9] = 1
    x[:, 10] = 1
    st = net.init_state(B, H, W)
    for _ in range(2):
        st, _ = net.segment(st, x)
    t = time.perf_counter()
    for _ in range(reps):
        for _ in range(2):
            st, _ = net.segment(st, x)
    return (time.perf_counter() - t) / reps


@torch.no_grad()
def moves_per_game(net, W, H, M, n_games, cap, chunk=25):
    games = moves = wins = 0
    t0 = time.perf_counter()
    while games < n_games and time.perf_counter() - t0 < cap:
        B = min(chunk, n_games - games)
        mines, counts = m.new_boards(B, W, H, M, 'cpu')
        rev = m.first_click(mines, counts)
        sa, sb = net.init_state(B, H, W)
        alive = torch.ones(B, dtype=torch.bool)
        won = (~rev & ~mines).sum((1, 2)) == 0
        for _ in range(W * H):
            idx = (alive & ~won).nonzero().squeeze(1)
            if idx.numel() == 0:
                break
            moves += idx.numel()
            r, mi, c = rev[idx], mines[idx], counts[idx]
            st = [sa[idx], sb[idx]]
            x = m.encode(r, c, M)
            for _ in range(2):
                st, logits = net.segment(st, x)
            sa[idx], sb[idx] = st
            click = m.policy_clicks(torch.sigmoid(logits.float()), r, 2e-3)
            hit = (click & mi).any((1, 2))
            nr = m.flood(r | (click & ~mi), mi, c)
            rev[idx] = nr
            alive[idx[hit]] = False
            won[idx] = ((~nr & ~mi).sum((1, 2)) == 0) & ~hit
        wins += int((won & alive).sum())
        games += B
    return dict(games=games, moves_per_game=moves / max(games, 1), win_rate=wins / max(games, 1),
                seconds=time.perf_counter() - t0)


res = {'threads': torch.get_num_threads()}
for name, make in MODELS.items():
    net = make()
    r = res[name] = {'params': sum(p.numel() for p in net.parameters()), 'boards': {}}
    print(f"== {name}: {r['params']:,} params", flush=True)
    for bname, (W, H, M) in BOARDS.items():
        cells = W * H
        b = r['boards'][bname] = {'gmacs_per_move': macs_per_move(net, H, W) / 1e9}
        b['ms_per_move_single'] = 1000 * move_time(net, H, W, 1, max(2, int(20 * 81 / cells)))
        B = max(4, 4096 // cells)
        b['ms_per_board_move_batched'] = 1000 * move_time(net, H, W, B, 3) / B
        g, cap = PLAY[name][bname]
        if g:
            b.update(moves_per_game(net, W, H, M, g, cap))
        print(f"  {bname}: {b}", flush=True)
    json.dump(res, open(OUT, 'w'), indent=2)
print('done')
