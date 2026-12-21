"""Tiny Recursive Model (TRM; Jolicoeur-Martineau 2025, arXiv:2510.04871) agent core for Minesweeper.

One shared network; latent z is refined n times from (x, y, z), then the answer state y from (y, z); T recursions,
the first T-1 without gradients, full backprop through the last one. Training, evaluation and the CLI are in
minesweeper_rm.py (--arch trm).

Multi-scale TRM (strategy 4, --z_scale K): the reasoning state z lives on a grid K times coarser than the board, so
each latent update spreads information K times further; the answer state y stays at full resolution, so the head
still gives one answer per cell. The same shared network runs at both scales. z_scale = 1 is the original TRM.
With a coarse z, y also receives the input at full resolution (y_input), since otherwise per-cell detail would reach
the answer only through a patch average; y_input=1 at z_scale=1 is the matching control (only the scale differs).
"""
import torch

from models_common import Core, Reasoner, down, up


class TRM(Core):
    """state = (y, z). One shared net; recursion = n latent updates z <- f(z + y + x), then y <- f(y + z)."""

    def __init__(s, cin=12, d=736, blocks=2, T=2, n=3, z_scale=1, y_input=None):
        super().__init__(cin, d)
        s.T, s.n, s.zs = T, n, z_scale
        s.y_input = z_scale > 1 if y_input is None else bool(y_input)    # default: on exactly when z is coarse
        s.net = Reasoner(d, blocks)

    def init_state(s, B, H, W):                               # y at full resolution, z on the coarse grid
        return [super().init_state(B, H, W)[0], super().init_state(B, -(-H // s.zs), -(-W // s.zs))[1]]

    def recursion(s, y, z, xe):
        H, W = y.shape[-2:]
        ctx = down(y + xe, s.zs)                              # y is fixed during the latent updates
        for _ in range(s.n):
            z = s.net(z, ctx)
        zy = up(z, s.zs, H, W)
        return s.net(y, zy + xe if s.y_input else zy), z

    def segment(s, state, x):
        y, z = state
        xe = s.embed(x)
        with torch.no_grad():
            for _ in range(s.T - 1):
                y, z = s.recursion(y, z, xe)
        y, z = s.recursion(y, z, xe)                          # full backprop through the last recursion
        return [y, z], s.head(y).squeeze(1)
