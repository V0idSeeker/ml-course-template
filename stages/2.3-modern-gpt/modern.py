"""Starter for stage 2.3: the parts of a modern decoder block."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        """x / sqrt(mean(x^2) + eps) * weight, over the last dimension."""
        raise NotImplementedError


def rope(x, positions, base=10000.0):
    """Rotate channel pairs (x[..., 2i], x[..., 2i+1]) by their position.

    x: (B, n_head, T, head_dim) with an even head_dim.
    positions: (T,) integer tensor, the absolute position of each token.
    The angle of pair i at position p is p * base ** (-2i / head_dim).
    Returns a tensor with the same shape as x.
    """
    raise NotImplementedError


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x):
        """w_down(silu(w_gate(x)) * w_up(x))."""
        raise NotImplementedError


class KVCache:
    """Keys and values of past tokens, shaped (B, n_kv_head, T_total, head_dim)."""

    def __init__(self):
        self.k = None
        self.v = None

    @property
    def length(self):
        """Number of tokens in the cache (0 when empty)."""
        raise NotImplementedError

    def update(self, k, v):
        """Append k and v along the time dimension; return the full (k, v)."""
        raise NotImplementedError


class GQAttention(nn.Module):
    """Causal grouped-query attention with RoPE and an optional KV cache."""

    def __init__(self, dim, n_head, n_kv_head):
        super().__init__()
        assert dim % n_head == 0 and n_head % n_kv_head == 0
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.head_dim = dim // n_head
        self.q_proj = nn.Linear(dim, n_head * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, n_kv_head * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, n_kv_head * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_head * self.head_dim, dim, bias=False)

    def forward(self, x, cache=None):
        """x: (B, T, dim) -> (B, T, dim).

        1. Project to q, k, v and split into heads (k and v have n_kv_head heads).
        2. Rotate q and k with rope. Positions start at cache.length, or at 0
           without a cache.
        3. With a cache, append k and v to it and use the full k and v.
        4. Repeat each k/v head n_head // n_kv_head times in a row.
        5. Scaled dot-product attention. A token sees all cached tokens, itself
           and earlier new tokens, never later ones.
        """
        raise NotImplementedError
