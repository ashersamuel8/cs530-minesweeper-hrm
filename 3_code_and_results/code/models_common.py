"""Building blocks shared by the HRM (minesweeper_rm.py) and TRM (trm.py) agents.

Residual 3x3-conv blocks with a global-pool bias and post-RMSNorm, so one model plays every board size; plus the
shared input embedding, 2-layer per-cell head and fixed initial latent states.
"""
import torch, torch.nn as nn, torch.nn.functional as F


def down(z, k):
    """Full grid -> k-times coarser grid (mean over k x k patches; partial edge patches allowed)."""
    return z if k == 1 else F.avg_pool2d(z, k, ceil_mode=True)


def up(z, k, H, W):
    """k-times coarser grid -> full H x W grid (each patch value copied, then cropped)."""
    return z if k == 1 else z.repeat_interleave(k, 2).repeat_interleave(k, 3)[:, :, :H, :W]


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

    def forward(s, x):
        h = s.c1(x) + s.gp(x.mean((2, 3)))[:, :, None, None]
        return s.n(x + s.c2(F.gelu(h)))


class Reasoner(nn.Module):
    """A recurrent module: add the injected input to the state, then run the blocks."""

    def __init__(s, d, n):
        super().__init__()
        s.blocks = nn.ModuleList([Block(d) for _ in range(n)])

    def forward(s, z, inj):
        z = z + inj
        for b in s.blocks:
            z = b(z)
        return z


class Core(nn.Module):
    """Shared input embedding, 2-layer per-cell head and fixed initial latent states."""

    def __init__(s, cin, d):
        super().__init__()
        s.embed = nn.Conv2d(cin, d, 3, padding=1)
        s.head = nn.Sequential(nn.Conv2d(d, d, 1), nn.GELU(), nn.Conv2d(d, 1, 1))
        s.register_buffer('init_a', torch.randn(1, d, 1, 1))
        s.register_buffer('init_b', torch.randn(1, d, 1, 1))

    def init_state(s, B, H, W):
        return [s.init_a.expand(B, -1, H, W).clone(), s.init_b.expand(B, -1, H, W).clone()]

    def readout(s, state):
        """The full-resolution tensor the head reads: logits = head(readout(state)). state[0] unless overridden."""
        return state[0]
