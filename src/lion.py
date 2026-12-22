"""Lion optimiser (Chen et al. 2023, arXiv 2302.06675)."""

from __future__ import annotations

import torch


class Lion(torch.optim.Optimizer):
    """With gradient g and stored momentum m (starts at 0), each step does, in this order:
        p <- p - lr * sign(b1 * m + (1 - b1) * g)
        m <- b2 * m + (1 - b2) * g
    Every entry of p therefore moves by exactly lr (or not at all if the sign is 0).
    Weight decay, if any, is decoupled as in AdamW: p <- p * (1 - lr * weight_decay) first.
    """

    def __init__(self, params, lr: float, betas: tuple[float, float] = (0.9, 0.99), weight_decay: float = 0.0):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self) -> None:
        for group in self.param_groups:
            b1, b2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["momentum"] = torch.zeros_like(p)
                m = state["momentum"]
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.sub_(torch.sign(b1 * m + (1 - b1) * p.grad), alpha=group["lr"])
                m.mul_(b2).add_(p.grad, alpha=1 - b2)
