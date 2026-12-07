"""Transformer attention shared by the legacy and experimental agents."""

from math import sqrt

import torch as T
from torch import nn


class Linear(nn.Linear):
    """Compute the matrix product and bias as separate operations."""

    def forward(self, x):
        out = x @ self.weight.T
        if self.bias is not None:
            out = out + self.bias
        return out


class SelfAttention(nn.Module):
    def __init__(self, input_size, embed_size, num_heads, mask=None, use_family_bias=False, *, linear=Linear):
        super().__init__()
        self.mask = mask
        self.emb_size = embed_size
        self.num_heads = num_heads
        self.head_dim = embed_size // num_heads

        assert (self.head_dim * num_heads == embed_size), "Embedding size needs to be divisible by heads"

        self.q_linear = nn.Sequential(
            linear(input_size, embed_size),
            T.nn.ReLU(),
            linear(embed_size, embed_size),
        )
        self.k_linear = nn.Sequential(
            linear(input_size, embed_size),
            T.nn.ReLU(),
            linear(embed_size, embed_size),
        )
        self.v_linear = nn.Sequential(
            linear(input_size, embed_size),
            T.nn.ReLU(),
            linear(embed_size, embed_size),
        )

        # Position-wise feed-forward block.
        self.feed_forward = nn.Sequential(
            linear(embed_size, 2 * embed_size),
            nn.ReLU(),
            linear(2 * embed_size, embed_size)
        )

        self.norm1 = nn.LayerNorm(embed_size)
        self.norm2 = nn.LayerNorm(embed_size)

        self.scale_fkt = 1 / sqrt(embed_size)
        if use_family_bias:
            self.family_bias = nn.Parameter(T.full((num_heads,), 0.1))

    def _scale_scores(self, energy):
        return energy / sqrt(self.emb_size)

    def forward(self, state_emb, valid=None, same_family=None):
        row_shape = state_emb.shape[:-1]
        head_shape = (*row_shape, self.num_heads, self.head_dim)
        queries = self.q_linear(state_emb)
        q = queries.reshape(head_shape)
        k = self.k_linear(state_emb).reshape(head_shape)
        v = self.v_linear(state_emb).reshape(head_shape)

        energy = T.einsum("...qhd,...khd->...hqk", q, k)
        if self.mask is not None:
            energy = energy.masked_fill(self.mask, float("-1e20"))

        scores = self._scale_scores(energy)
        if same_family is not None:
            scores = scores + self.family_bias[:, None, None] * same_family.unsqueeze(-3)
        if valid is not None:
            scores = scores.masked_fill(~valid[..., None, None, :], float("-inf"))
        weights = T.softmax(scores, dim=-1)

        attention = T.einsum("...hql,...lhd->...qhd", weights, v).reshape_as(queries)
        x = self.norm1(attention + queries)
        out = self.norm2(x + self.feed_forward(x))
        if valid is not None:
            out = out * valid[..., None]
        return out, weights
