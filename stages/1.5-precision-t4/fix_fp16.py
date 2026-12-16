"""Stage 1.5 starter: a NaN-ing fp16 masked attention. Fix the bug."""

import torch


def masked_attention_fp16(q, k, v, mask):
    """Scaled dot-product attention in float16 with a boolean mask.

    q, k, v: float16 tensors of shape (..., T, D).
    mask: bool tensor broadcastable to (..., T, T); True means the key is visible.
    Returns attention output with the same shape and dtype as v.

    BUG: the additive mask uses -1e9, which overflows to -inf when cast to fp16.
    An all-masked query row then softmaxes to NaN.
    """
    scale = q.shape[-1] ** -0.5
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    bias = torch.where(mask, 0.0, -1e9).to(scores.dtype)
    scores = scores + bias
    weights = torch.softmax(scores, dim=-1)
    return torch.matmul(weights, v)
