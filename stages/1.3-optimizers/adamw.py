"""Starter for stage 1.3: AdamW and a warmup + cosine learning-rate schedule."""

import math


class AdamW:
    """AdamW optimizer over a fixed nested list of float parameters."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2):
        """Store params and initialize moments and the step counter.

        params: arbitrary nested list structure of floats. The optimizer mutates
        these lists in place when step(grads) is called.
        """
        raise NotImplementedError

    def step(self, grads):
        """Apply one AdamW update with gradients shaped like params."""
        raise NotImplementedError


def cosine_lr(step, total_steps, base_lr=1.0, min_lr=0.0, warmup_steps=0):
    """Warmup + cosine decay learning rate.

    - For step < warmup_steps (when warmup_steps > 0):
          base_lr * step / warmup_steps
    - For step >= total_steps: min_lr
    - Otherwise: min_lr + 0.5 * (base_lr - min_lr) *
          (1 + cos(pi * (step - warmup_steps) / (total_steps - warmup_steps)))
    """
    raise NotImplementedError
