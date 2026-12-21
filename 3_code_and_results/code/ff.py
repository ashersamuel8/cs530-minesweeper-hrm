"""Feed-forward baseline for Minesweeper (--arch ff): the non-recursive control for "is recursion better?" (PLAN.md Q2).

The same residual blocks, input embedding and per-cell head as HRM, TRM and the propagation net (models_common.py),
but applied once, in a stack of distinct blocks:
  - no shared weights: every block has its own parameters;
  - no iteration: one pass per segment, so extra segments or play-time passes change nothing;
  - no memory: nothing is carried from one move to the next. The state slots exist only because the trainer and the
    strategies expect them: state[0] holds the last block's features (what the head reads, so latent optimization,
    the value head and search work unchanged), state[1] is a placeholder. Neither is used as an input.

Two sizes answer two versions of the question:
  - --blocks 8 at d=192: the parameter count of HRM medium (~5.7M), with 1/6 of its compute per move;
  - --blocks 48 at d=192: HRM medium's depth of computation (48 block passes per move), with ~6x its parameters.

Training, evaluation and the CLI are in minesweeper_rm.py (--arch ff).
"""
import torch, torch.nn as nn

from models_common import Block, Core, input_mask


class FF(Core):
    """state = (features, unused). One segment: z = blocks[-1](...blocks[0](embed(x))), logits = head(z)."""

    def __init__(s, cin=12, d=192, blocks=8):
        super().__init__(cin, d)
        s.blocks = nn.ModuleList([Block(d) for _ in range(blocks)])

    def init_state(s, B, H, W, mask=None):
        z = super().init_state(B, H, W, mask)[0]
        return [z, z.new_zeros(B, 1, 1, 1)]

    def segment(s, state, x, mask=None):
        """mask: the board's cells (see models_common); default: read from x. The incoming state is ignored."""
        m = input_mask(x, mask)
        z = s.embed(x)
        for b in s.blocks:
            z = b(z, m)
        return [z, state[1]], s.head(z).squeeze(1)
