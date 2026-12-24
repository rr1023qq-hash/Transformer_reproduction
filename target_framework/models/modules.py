"""Scaled dot-product attention, ported from the baseline's Modules.py."""

import jittor as jt
from jittor import nn


class ScaledDotProductAttention(nn.Module):
    def __init__(self, temperature, attn_dropout=0.1):
        super().__init__()
        self.temperature = temperature
        self.dropout = nn.Dropout(attn_dropout)

    def execute(self, q, k, v, mask=None):
        """Map [B, H, Q, Dk], [B, H, K, Dk], [B, H, K, Dv] to output and weights.

        The output is [B, H, Q, Dv]. The weights are [B, H, Q, K].
        A broadcastable mask uses True at allowed key positions.
        """
        scores = nn.bmm_transpose(q / self.temperature, k)
        if mask is not None:
            mask = mask != 0
            scores = jt.where(mask, scores, -1e9)

        weights = nn.softmax(scores, dim=-1)
        if mask is not None:
            # An entirely masked row has zero probability at every key.
            weights = jt.where(mask, weights, 0.0)
        weights = self.dropout(weights)
        return nn.bmm(weights, v), weights
