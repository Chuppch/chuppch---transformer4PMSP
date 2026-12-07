"""Transformer attention shared by the legacy and experimental agents."""

from math import sqrt

import torch as T
from torch import nn


class SelfAttention(nn.Module):
    def __init__(self, input_size, embed_size, num_heads, mask=None, use_family_bias=False):
        super().__init__()
        self.mask = mask
        self.emb_size = embed_size
        self.num_heads = num_heads
        self.head_dim = embed_size // num_heads

        assert (self.head_dim * num_heads == embed_size), "Embedding size needs to be divisible by heads"

        """2 Layer Attention"""
        self.q_linear = nn.Sequential(
            nn.Linear(input_size, embed_size),
            T.nn.ReLU(),
            nn.Linear(embed_size, embed_size),
        )
        self.k_linear = nn.Sequential(
            nn.Linear(input_size, embed_size),
            T.nn.ReLU(),
            nn.Linear(embed_size, embed_size),
        )
        self.v_linear = nn.Sequential(
            nn.Linear(input_size, embed_size),
            T.nn.ReLU(),
            nn.Linear(embed_size, embed_size),
        )

        # Position-wise feed-forward block.
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_size, 2 * embed_size),
            nn.ReLU(),
            nn.Linear(2 * embed_size, embed_size)
        )

        self.norm1 = nn.LayerNorm(embed_size)
        self.norm2 = nn.LayerNorm(embed_size)

        self.scale_fkt = 1 / sqrt(embed_size)
        if use_family_bias:
            self.family_bias = nn.Parameter(T.full((num_heads,), 0.1))

    def forward(self, state_emb, valid=None, same_family=None):
        # get the number of trianing examples
        n = state_emb.shape[0]  # number of samples
        dim = state_emb.shape[1]  # dimension of q, k, v

        queries = self.q_linear(state_emb)  # (sample numbers, q dim, emb_size)
        keys = self.k_linear(state_emb)
        values = self.v_linear(state_emb)

        queries = queries.reshape(n, dim, self.num_heads, self.head_dim)
        keys = keys.reshape(n, dim, self.num_heads, self.head_dim)
        values = values.reshape(n, dim, self.num_heads, self.head_dim)

        # n: number of samples
        # q,k: dim of q and k, which is same here
        # h: number of heads
        # d: head dim, equal to emb_size//num_head
        energy = T.einsum("nqhd,nkhd->nhqk", [queries, keys])
        if self.mask is not None:
            energy = energy.masked_fill(self.mask, float("-1e20"))

        attention_alpha = energy * self.scale_fkt
        if same_family is not None:
            attention_alpha = attention_alpha + self.family_bias[None, :, None, None] * same_family[:, None]
        if valid is not None:
            attention_alpha = attention_alpha.masked_fill(~valid[:, None, None, :], float('-inf'))
        attention_a = T.softmax(attention_alpha, dim=3)

        # attention times values
        attention = T.einsum("nhql,nlhd->nqhd", [attention_a, values]).reshape(n, dim, self.num_heads * self.head_dim)
        queries = queries.reshape(n, dim, self.num_heads * self.head_dim)

        # add norm
        x = self.norm1(attention + queries)
        forward = self.feed_forward(x)
        out = self.norm2(x + forward)
        if valid is not None:
            out = out * valid[..., None]
        return out, attention_a
