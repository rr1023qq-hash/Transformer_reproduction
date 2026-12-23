"""Multi-head attention and feed-forward, ported from SubLayers.py."""

from jittor import nn

from .modules import ScaledDotProductAttention


class LayerNorm(nn.LayerNorm):
    def execute(self, x):
        """Normalize over the final dimensions using centered variance."""
        dims = list(range(-len(self.normalized_shape), 0))
        centered = x - x.mean(dims, keepdims=True)
        variance = (centered * centered).mean(dims, keepdims=True)
        normalized = centered / (variance + self.eps).sqrt()
        return normalized * self.weight + self.bias


class MultiHeadAttention(nn.Module):
    def __init__(self, n_head, d_model, d_k, d_v, dropout=0.1):
        super().__init__()
        self.n_head = n_head
        self.d_k = d_k
        self.d_v = d_v
        self.w_qs = nn.Linear(d_model, n_head * d_k, bias=False)
        self.w_ks = nn.Linear(d_model, n_head * d_k, bias=False)
        self.w_vs = nn.Linear(d_model, n_head * d_v, bias=False)
        self.fc = nn.Linear(n_head * d_v, d_model, bias=False)
        self.attention = ScaledDotProductAttention(temperature=d_k ** 0.5)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = LayerNorm(d_model, eps=1e-6)

    def execute(self, q, k, v, mask=None):
        """Return [B, Q, D] output and [B, H, Q, K] weights.

        Q, K and V use [batch, length, d_model]. A rank-three mask uses
        [B, Q, K] or a broadcastable shape such as [B, 1, K].
        """
        batch_size, query_length, _ = q.shape
        residual = q
        q = self.w_qs(q).reshape(batch_size, query_length, self.n_head, self.d_k)
        k = self.w_ks(k).reshape(batch_size, k.shape[1], self.n_head, self.d_k)
        v = self.w_vs(v).reshape(batch_size, v.shape[1], self.n_head, self.d_v)

        # [B, L, H, D_head] -> [B, H, L, D_head]
        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)
        if mask is not None and mask.ndim == 3:
            mask = mask.unsqueeze(1)

        context, weights = self.attention(q, k, v, mask)
        context = context.permute(0, 2, 1, 3).reshape(batch_size, query_length, -1)
        return self.layer_norm(residual + self.dropout(self.fc(context))), weights


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_in, d_hid, dropout=0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_in, d_hid)
        self.w_2 = nn.Linear(d_hid, d_in)
        self.layer_norm = LayerNorm(d_in, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def execute(self, x):
        """Apply the same D -> FF -> D transformation at each [B, L] position."""
        hidden = self.w_2(nn.relu(self.w_1(x)))
        return self.layer_norm(x + self.dropout(hidden))
