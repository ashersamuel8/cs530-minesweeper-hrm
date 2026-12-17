"""Tiny Recursive Model (TRM; Jolicoeur-Martineau 2025, arXiv:2510.04871) agent core for Minesweeper.

One shared network; latent z is refined n times from (x, y, z), then the answer state y from (y, z); T recursions,
the first T-1 without gradients, full backprop through the last one. Training, evaluation and the CLI are in
minesweeper_rm.py (--arch trm).
"""
import torch

from models_common import Core, Reasoner


class TRM(Core):
    """state = (y, z). One shared net; recursion = n latent updates z <- f(z + y + x), then y <- f(y + z)."""

    def __init__(s, cin=12, d=736, blocks=2, T=2, n=3):
        super().__init__(cin, d)
        s.T, s.n = T, n
        s.net = Reasoner(d, blocks)

    def recursion(s, y, z, xe):
        for _ in range(s.n):
            z = s.net(z, y + xe)
        return s.net(y, z), z

    def segment(s, state, x):
        y, z = state
        xe = s.embed(x)
        with torch.no_grad():
            for _ in range(s.T - 1):
                y, z = s.recursion(y, z, xe)
        y, z = s.recursion(y, z, xe)                          # full backprop through the last recursion
        return [y, z], s.head(y).squeeze(1)
