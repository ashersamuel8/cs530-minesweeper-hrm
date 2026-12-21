"""Building blocks shared by the HRM (minesweeper_rm.py) and TRM (trm.py) agents.

Residual 3x3-conv blocks with a global-pool bias and post-RMSNorm, so one model plays every board size; plus the
shared input embedding, 2-layer per-cell head and fixed initial latent states.

Boards of any shape: a board is a 0/1 mask of the cells that exist (holes, irregular outlines, and padding when boards
of different sizes share a batch). The models read it from encode()'s on-board channel (board_mask), zero every state
outside it after each block, pool board-wide summaries and coarse grids over its cells only, and so give the same
answers for a board whatever padding surrounds it. On a full rectangle the mask is all ones and nothing changes.
"""
import torch, torch.nn as nn, torch.nn.functional as F


MASK_CH = 10                                                  # encode(): channel 10 = 1 on board cells, else 0


def board_mask(x):
    """(B,1,H,W) mask of the cells that exist, read from the encoded input's on-board channel, in x's dtype."""
    return (x[:, MASK_CH:MASK_CH + 1] > 0.5).to(x.dtype)


def input_mask(x, mask=None):
    """The board mask a model segment uses: the one passed in (any of (B,H,W) / (B,1,H,W), bool or float), else
    board_mask(x). (B,1,H,W) in x's dtype."""
    if mask is None:
        return board_mask(x)
    return mask.reshape(x.shape[0], 1, *x.shape[-2:]).to(x.dtype)


def down(z, k, m=None):
    """Full grid -> k-times coarser grid: mean over the on-board cells of each k x k patch (all cells if m is None;
    partial edge patches allowed). A coarse cell with no on-board cell gets 0."""
    if k == 1:
        return z
    if m is None:
        return F.avg_pool2d(z, k, ceil_mode=True)
    return F.avg_pool2d(z * m, k, ceil_mode=True) / F.avg_pool2d(m, k, ceil_mode=True).clamp(min=1e-6)


def down_mask(m, k):
    """The coarse-grid mask: a coarse cell exists if any cell of its k x k patch does."""
    return m if k == 1 else (F.avg_pool2d(m, k, ceil_mode=True) > 0).to(m.dtype)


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

    def forward(s, x, m=None):
        if m is None:
            h = s.c1(x) + s.gp(x.mean((2, 3)))[:, :, None, None]
            return s.n(x + s.c2(F.gelu(h)))
        x = x * m                                             # cells off the board hold nothing
        summary = (x.float().sum((2, 3)) / m.float().sum((2, 3)).clamp(min=1)).to(x.dtype)   # mean over the board
        h = F.gelu(s.c1(x) + s.gp(summary)[:, :, None, None]) * m
        return s.n(x + s.c2(h)) * m


class Reasoner(nn.Module):
    """A recurrent module: add the injected input to the state, then run the blocks."""

    def __init__(s, d, n):
        super().__init__()
        s.blocks = nn.ModuleList([Block(d) for _ in range(n)])

    def forward(s, z, inj, m=None):
        z = z + inj
        for b in s.blocks:
            z = b(z, m)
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
        """mask (B,1,H,W), optional: zero the states off the board. The blocks do that anyway on the first step."""
        st = [s.init_a.expand(B, -1, H, W).clone(), s.init_b.expand(B, -1, H, W).clone()]
        return st if mask is None else [z * mask.to(z.dtype) for z in st]

    def readout(s, state):
        """The full-resolution tensor the head reads: logits = head(readout(state)). state[0] unless overridden."""
        return state[0]
