"""Attention pooling in fp16. Training gives NaN: find out why and fix it."""

import torch


def attention_pool(x, query, pad_mask):
    """Pool token vectors into one vector per row.

    x: float16 (B, T, D) token vectors.
    query: float16 (D,) learned query.
    pad_mask: bool (B, T), True for real tokens and False for padding.
    Returns float16 (B, D). Padding must not affect the result, and a row that is
    entirely padding must return zeros.
    """
    scores = x @ query * x.shape[-1] ** -0.5
    bias = torch.where(pad_mask, 0.0, -1e9).to(scores.dtype)
    weights = torch.softmax(scores + bias, dim=-1)
    return (weights[:, None, :] @ x)[:, 0]
