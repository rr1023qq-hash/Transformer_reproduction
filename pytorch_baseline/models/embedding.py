"""Token embeddings with optional Transformer input scaling."""

from torch import nn


class Embedding(nn.Embedding):
    def forward(self, token_ids, scale=True):
        """Map [B, L] IDs to [B, L, D], with square-root scaling by default."""
        embeddings = super().forward(token_ids)
        if scale:
            embeddings *= self.embedding_dim ** 0.5
        return embeddings
