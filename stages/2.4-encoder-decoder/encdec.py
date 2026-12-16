"""Starter for stage 2.4: encoder-decoder cross-attention, shift_right, greedy decoding."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout=0.0):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.block_size = block_size
        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size),
        )

    def forward(self, x):
        """Decoder self-attention with the same causal mask as stage 2.2."""
        raise NotImplementedError


class CrossAttention(nn.Module):
    def __init__(self, d_model, n_head, dropout=0.0):
        super().__init__()
        assert d_model % n_head == 0
        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_out, enc_mask=None):
        """Cross-attend decoder states x (B, T, D) to encoder states (B, S, D).

        Queries come from x, keys and values from enc_out. enc_mask, when given,
        is a bool tensor (B, S) where True means the source position is visible.
        Returns (B, T, D).
        """
        raise NotImplementedError


class DecoderBlock(nn.Module):
    def __init__(self, d_model, n_head, block_size, dropout=0.0):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model)
        self.self_attn = CausalSelfAttention(d_model, n_head, block_size, dropout)
        self.ln_2 = nn.LayerNorm(d_model)
        self.cross_attn = CrossAttention(d_model, n_head, dropout)
        self.ln_3 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, enc_out, enc_mask=None):
        """Pre-LN transformer block with self-attention, cross-attention, then MLP."""
        raise NotImplementedError


def shift_right(input_ids, pad_id=0):
    """Shift decoder targets right, inserting pad_id at position 0.

    input_ids: (..., T) tensor -> same shape: [pad, tok_0, ..., tok_{T-2}].
    """
    raise NotImplementedError


def greedy_decode(
    decoder_fn,
    encoder_out,
    start_id,
    max_new_tokens,
    eos_id=None,
    pad_id=0,
):
    """Greedy decoding for a batch.

    decoder_fn(decoder_input_ids, encoder_out) returns logits (B, T, V).
    Start with decoder_input_ids filled with start_id, shape (B, 1).
    For each of max_new_tokens steps, take argmax of logits[:, -1, :], append it,
    and once a row generates eos_id fill all its later tokens with pad_id instead
    of calling argmax output. Return the full (B, 1 + max_new_tokens) id tensor.
    """
    raise NotImplementedError
