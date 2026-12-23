"""Encoder and decoder layer composition, ported from Layers.py."""

from jittor import nn

from .sublayers import MultiHeadAttention, PositionwiseFeedForward


class EncoderLayer(nn.Module):
    def __init__(self, d_model, d_inner, n_head, d_k, d_v, dropout=0.1):
        super().__init__()
        self.slf_attn = MultiHeadAttention(n_head, d_model, d_k, d_v, dropout)
        self.pos_ffn = PositionwiseFeedForward(d_model, d_inner, dropout)

    def execute(self, enc_input, slf_attn_mask=None):
        """Return [B, S, D] encoder features and [B, H, S, S] self-attention."""
        output, weights = self.slf_attn(enc_input, enc_input, enc_input, slf_attn_mask)
        return self.pos_ffn(output), weights


class DecoderLayer(nn.Module):
    def __init__(self, d_model, d_inner, n_head, d_k, d_v, dropout=0.1):
        super().__init__()
        self.slf_attn = MultiHeadAttention(n_head, d_model, d_k, d_v, dropout)
        self.enc_attn = MultiHeadAttention(n_head, d_model, d_k, d_v, dropout)
        self.pos_ffn = PositionwiseFeedForward(d_model, d_inner, dropout)

    def execute(self, dec_input, enc_output, slf_attn_mask=None, dec_enc_attn_mask=None):
        """Return [B, T, D], [B, H, T, T] and [B, H, T, S]."""
        output, self_weights = self.slf_attn(dec_input, dec_input, dec_input, slf_attn_mask)
        output, cross_weights = self.enc_attn(output, enc_output, enc_output, dec_enc_attn_mask)
        return self.pos_ffn(output), self_weights, cross_weights
