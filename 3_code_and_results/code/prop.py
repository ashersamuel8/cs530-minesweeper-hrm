"""Propagation network for Minesweeper (strategy 5): learned constraint propagation by one small, repeated block.

After Value Iteration Networks (Tamar et al. 2016), where one convolution applied many times performs value iteration
on a grid, and recurrent "deep thinking" networks (Bansal et al. 2022), which re-inject the input at every iteration
("recall") and train on a random number of iterations so that running longer at test time keeps improving the answer.

Each 3x3 iteration moves information one cell further, which matches how a deduction spreads through Minesweeper:
a clue settles a cell, which settles the next clue, and so on along the frontier. Unlike HRM there is no hierarchy and
no second module; unlike TRM there is no separate answer/reasoning state. Depth comes only from repetition.

Training, evaluation and the CLI are in minesweeper_rm.py (--arch prop).
"""
import torch

from models_common import Core, Reasoner, input_mask


class Prop(Core):
    """state = (z, unused). Per segment: z <- f(z + x) repeated k times, with one shared block f.

    k = iters at play time; while training (gradients on), k is drawn uniformly from [iters_min, iters]. Gradients flow
    through the last grad_iters iterations (0 = all of them). The second state slot is a placeholder so the model fits
    the trainer's two-state interface; z itself is carried from move to move like HRM's and TRM's states."""

    def __init__(s, cin=12, d=128, blocks=1, iters=30, iters_min=10, grad_iters=0):
        super().__init__(cin, d)
        if not 1 <= iters_min <= iters:
            raise ValueError(f'need 1 <= iters_min <= iters, got iters_min={iters_min}, iters={iters}')
        s.iters, s.iters_min, s.grad_iters = iters, iters_min, grad_iters
        s.net = Reasoner(d, blocks)

    def init_state(s, B, H, W, mask=None):
        z = super().init_state(B, H, W, mask)[0]
        return [z, z.new_zeros(B, 1, 1, 1)]

    def segment(s, state, x, mask=None):
        """mask: the board's cells (see models_common); default: read from x. Blocks keep every state 0 off it."""
        z, aux = state
        m = input_mask(x, mask)
        xe = s.embed(x)
        k = s.iters
        if s.training and torch.is_grad_enabled():            # random depth only for training updates
            k = int(torch.randint(s.iters_min, s.iters + 1, (1,)))
        g = k if s.grad_iters <= 0 else min(k, s.grad_iters)
        with torch.no_grad():
            for _ in range(k - g):
                z = s.net(z, xe, m)
        for _ in range(g):
            z = s.net(z, xe, m)                                  # input re-injected every iteration ("recall")
        return [z, aux], s.head(z).squeeze(1)
