"""Record real games by the trained HRM-Medium, move by move, for the video.

  python record_games.py --board 30x16x99 --seed 1 --games 8

Same policy and rules as `minesweeper_rm.py eval` (carried state, first click = top-left corner, no solver).
For every move it stores the predicted mine risks after each update of the slow module, the clicked cells and the
result. Writes traces/<board>_s<seed>.pkl and prints one line per game.
"""
import argparse
import os
import pickle
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = os.path.join(HERE, '..', '3_code_and_results')
sys.path.insert(0, os.path.join(MAIN, 'code'))
import minesweeper_rm as rm  # noqa: E402

CKPT = os.path.join(MAIN, 'checkpoints', 'hrm_medium_onpolicy_5.7M_4090_7.3h.pt')


@torch.no_grad()
def record(net, S, thr, W, H, M, n):
    readouts = []                                       # zH after every slow update, read by the network's own head
    net.H.register_forward_hook(lambda m, i, o: readouts.append(o))
    mines, counts = rm.new_boards(n, W, H, M, 'cpu')
    rev = rm.first_click(mines, counts)
    sa, sb = net.init_state(n, H, W)
    games = [dict(mines=mines[g].numpy(), counts=counts[g].numpy(), moves=[], won=None) for g in range(n)]
    live = list(range(n))
    while live:
        idx = torch.tensor(live)
        r, mi, c = rev[idx], mines[idx], counts[idx]
        st, x = [sa[idx], sb[idx]], rm.encode(r, c, M)
        readouts.clear()
        for _ in range(S):
            st, logits = net.segment(st, x)
        sa[idx], sb[idx] = st
        steps = torch.stack([torch.sigmoid(net.head(z).squeeze(1)) for z in readouts], 1)
        pr = torch.sigmoid(logits)
        assert torch.allclose(steps[:, -1], pr, atol=1e-5)
        click = rm.policy_clicks(pr, r, thr)
        forced = ~((pr < thr) & ~r).any((1, 2))
        hit = (click & mi).any((1, 2))
        nr = rm.flood(r | (click & ~mi), mi, c)
        rev[idx] = nr
        won = ((~nr & ~mi).sum((1, 2)) == 0) & ~hit
        nxt = []
        for j, g in enumerate(live):
            games[g]['moves'].append(dict(before=r[j].numpy().copy(), steps=steps[j].numpy(), click=click[j].numpy(),
                                          guess=bool(forced[j]), after=nr[j].numpy().copy(), hit=bool(hit[j])))
            if hit[j] or won[j]:
                games[g]['won'] = bool(won[j])
            else:
                nxt.append(g)
        live = nxt
    return games


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--board', default='30x16x99')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--games', type=int, default=8)
    a = ap.parse_args()
    W, H, M = map(int, a.board.split('x'))
    ck = torch.load(CKPT, map_location='cpu', weights_only=True)
    net = rm.build(ck['cfg'])
    rm.load_weights(net, ck[ck.get('use', 'ema')])
    net.eval()
    torch.manual_seed(a.seed)
    games = record(net, ck['S'], ck['thr'], W, H, M, a.games)
    with open(os.path.join(HERE, 'traces', f'{a.board}_s{a.seed}.pkl'), 'wb') as f:
        pickle.dump(dict(board=a.board, seed=a.seed, thr=ck['thr'], games=games), f)
    for g, G in enumerate(games):
        gs = [m['steps'][-1][m['click']].min() for m in G['moves'] if m['guess']]
        done = (G['moves'][-1]['after'] & ~G['mines']).sum() / (W * H - M)
        print(f"{a.board} s{a.seed} g{g} {'WON ' if G['won'] else 'lost'} moves={len(G['moves'])} opened={done:.0%} "
              f"last={'guess' if G['moves'][-1]['guess'] else 'sure'} guess risks={np.round(gs, 2).tolist()}")
