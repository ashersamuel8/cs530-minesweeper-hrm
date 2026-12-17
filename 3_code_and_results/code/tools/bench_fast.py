"""Quick CPU timing of the big neural models: per-move latency (1 board) and compute per move; plus expert moves/game
for HRM medium from a few games. Usage: python bench_fast.py [checkpoint dir, default ../checkpoints]"""
import os, sys, time
import torch, torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # minesweeper_hrm_project/
CODE = os.path.join(ROOT, 'code')
CKPT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'checkpoints')
sys.path.insert(0, CODE)
import minesweeper_rm as m


def load(path):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    net = m.build(ck['cfg'])
    net.load_state_dict({k: v.float() for k, v in ck[ck.get('use', 'ema')].items()})
    return net.eval()


def gmacs(net, H, W):
    tot = [0]

    def hook(mod, i, o):
        if isinstance(mod, nn.Conv2d):
            tot[0] += o.numel() * mod.in_channels * mod.kernel_size[0] * mod.kernel_size[1]
        elif isinstance(mod, nn.Linear):
            tot[0] += o.numel() * mod.in_features
    hs = [x.register_forward_hook(hook) for x in net.modules() if isinstance(x, (nn.Conv2d, nn.Linear))]
    with torch.no_grad():
        st = net.init_state(1, H, W)
        for _ in range(2):
            st, _ = net.segment(st, torch.zeros(1, 12, H, W))
    for h in hs:
        h.remove()
    return tot[0] / 1e9


@torch.no_grad()
def latency_ms(net, H, W, reps):
    x = torch.zeros(1, 12, H, W)
    st = net.init_state(1, H, W)
    for _ in range(2):
        st, _ = net.segment(st, x)
    t = time.perf_counter()
    for _ in range(reps):
        for _ in range(2):
            st, _ = net.segment(st, x)
    return 1000 * (time.perf_counter() - t) / reps


for name, path in [('HRM medium', 'hrm_medium_5.7M_kaggle_5h.pt'), ('HRM large', 'hrm_large_22.6M_kaggle_5h.pt'),
                   ('TRM', 'trm_21.2M_kaggle_30min.pt')]:
    net = load(f'{CKPT}/{path}')
    for b, (W, H) in {'9x9': (9, 9), '16x16': (16, 16), '30x16': (30, 16)}.items():
        reps = 3 if W * H < 300 else 2
        print(f"{name:10s} {b:6s} {gmacs(net, H, W):7.2f} GMAC/move  {latency_ms(net, H, W, reps):8.1f} ms/move (1 board)",
              flush=True)

# expert moves per game for HRM medium (8 games played together)
net = load(f'{CKPT}/hrm_medium_5.7M_kaggle_5h.pt')
W, H, M, B = 30, 16, 99, 8
with torch.no_grad():
    mines, counts = m.new_boards(B, W, H, M, 'cpu')
    rev = m.first_click(mines, counts)
    sa, sb = net.init_state(B, H, W)
    alive = torch.ones(B, dtype=torch.bool)
    won = (~rev & ~mines).sum((1, 2)) == 0
    moves = 0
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
        click = m.policy_clicks(torch.sigmoid(logits), r, 2e-3)
        hit = (click & mi).any((1, 2))
        nr = m.flood(r | (click & ~mi), mi, c)
        rev[idx] = nr
        alive[idx[hit]] = False
        won[idx] = ((~nr & ~mi).sum((1, 2)) == 0) & ~hit
print(f"HRM medium expert: {moves / B:.1f} moves per game over {B} games ({int((won & alive).sum())} won)")
