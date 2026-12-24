"""Batch-first Transformer assembly, ported from the baseline's Models.py."""

import numpy as np
import jittor as jt
from jittor import nn

from .models.layers import DecoderLayer, EncoderLayer
from .models.sublayers import LayerNorm


def get_pad_mask(seq, pad_idx):
    """Return [B, 1, L] with True for valid keys."""
    return (seq != pad_idx).unsqueeze(1)


def get_subsequent_mask(seq):
    """Return the inclusive lower-triangular mask [1, L, L]."""
    positions = jt.arange(seq.shape[1])
    return (positions.unsqueeze(1) >= positions.unsqueeze(0)).unsqueeze(0)


class PaddingEmbedding(nn.Embedding):
    """Skip lookup gradients for PAD while retaining its stored vector."""

    def execute(self, ids):
        values = super().execute(ids)
        return jt.where((ids != self.padding_idx).unsqueeze(-1), values, values.detach())


class PositionalEncoding(nn.Module):
    def __init__(self, d_hid, n_position=200):
        super().__init__()
        positions = np.arange(n_position, dtype=np.float64)[:, None]
        channels = np.arange(d_hid)
        angles = positions / np.power(10000.0, 2 * (channels // 2) / d_hid)
        angles[:, 0::2] = np.sin(angles[:, 0::2])
        angles[:, 1::2] = np.cos(angles[:, 1::2])
        self.register_buffer("pos_table", jt.array(angles[None].astype(np.float32)).stop_grad())

    def execute(self, x):
        """Add fixed sinusoidal positions to [B, L, D]."""
        length = x.shape[1]
        if length > self.pos_table.shape[1]:
            raise ValueError(f"Sequence length {length} exceeds {self.pos_table.shape[1]} positions.")
        return x + self.pos_table[:, :length]


class Encoder(nn.Module):
    def __init__(
        self, n_src_vocab, d_word_vec, n_layers, n_head, d_k, d_v,
        d_model, d_inner, pad_idx, dropout=0.1, n_position=200, scale_emb=False,
    ):
        super().__init__()
        self.src_word_emb = PaddingEmbedding(n_src_vocab, d_word_vec, padding_idx=pad_idx)
        self.position_enc = PositionalEncoding(d_word_vec, n_position)
        self.dropout = nn.Dropout(dropout)
        self.layer_stack = nn.ModuleList([
            EncoderLayer(d_model, d_inner, n_head, d_k, d_v, dropout)
            for _ in range(n_layers)
        ])
        self.layer_norm = LayerNorm(d_model, eps=1e-6)
        self.embedding_scale = d_model ** 0.5 if scale_emb else 1.0

    def execute(self, src_seq, src_mask, return_attns=False):
        """Encode source IDs [B, S] to memory [B, S, D]."""
        output = self.src_word_emb(src_seq) * self.embedding_scale
        output = self.layer_norm(self.dropout(self.position_enc(output)))
        attention = []
        for layer in self.layer_stack:
            output, weights = layer(output, src_mask)
            if return_attns:
                attention.append(weights)
        return (output, attention) if return_attns else (output,)


class Decoder(nn.Module):
    def __init__(
        self, n_trg_vocab, d_word_vec, n_layers, n_head, d_k, d_v,
        d_model, d_inner, pad_idx, n_position=200, dropout=0.1, scale_emb=False,
    ):
        super().__init__()
        self.trg_word_emb = PaddingEmbedding(n_trg_vocab, d_word_vec, padding_idx=pad_idx)
        self.position_enc = PositionalEncoding(d_word_vec, n_position)
        self.dropout = nn.Dropout(dropout)
        self.layer_stack = nn.ModuleList([
            DecoderLayer(d_model, d_inner, n_head, d_k, d_v, dropout)
            for _ in range(n_layers)
        ])
        self.layer_norm = LayerNorm(d_model, eps=1e-6)
        self.embedding_scale = d_model ** 0.5 if scale_emb else 1.0

    def execute(self, trg_seq, trg_mask, enc_output, src_mask, return_attns=False):
        """Decode target-prefix IDs [B, T] into [B, T, D]."""
        output = self.trg_word_emb(trg_seq) * self.embedding_scale
        output = self.layer_norm(self.dropout(self.position_enc(output)))
        self_attention, cross_attention = [], []
        for layer in self.layer_stack:
            output, self_weights, cross_weights = layer(output, enc_output, trg_mask, src_mask)
            if return_attns:
                self_attention.append(self_weights)
                cross_attention.append(cross_weights)
        return (output, self_attention, cross_attention) if return_attns else (output,)


class Transformer(nn.Module):
    def __init__(
        self, n_src_vocab, n_trg_vocab, src_pad_idx, trg_pad_idx,
        d_word_vec=512, d_model=512, d_inner=2048, n_layers=6, n_head=8,
        d_k=64, d_v=64, dropout=0.1, n_position=200,
        trg_emb_prj_weight_sharing=True, emb_src_trg_weight_sharing=False,
        scale_emb_or_prj="emb",
    ):
        super().__init__()
        if d_word_vec != d_model:
            raise ValueError("d_word_vec must equal d_model for the residual connections.")
        if scale_emb_or_prj not in {"emb", "prj", "none"}:
            raise ValueError("scale_emb_or_prj must be 'emb', 'prj', or 'none'.")
        if emb_src_trg_weight_sharing and n_src_vocab != n_trg_vocab:
            raise ValueError("Shared source and target embeddings require equal vocabulary sizes.")

        self.src_pad_idx, self.trg_pad_idx = src_pad_idx, trg_pad_idx
        self.d_model = d_model
        scale_emb = trg_emb_prj_weight_sharing and scale_emb_or_prj == "emb"
        self.scale_prj = trg_emb_prj_weight_sharing and scale_emb_or_prj == "prj"
        self.encoder = Encoder(
            n_src_vocab, d_word_vec, n_layers, n_head, d_k, d_v, d_model, d_inner,
            src_pad_idx, dropout=dropout, n_position=n_position, scale_emb=scale_emb,
        )
        self.decoder = Decoder(
            n_trg_vocab, d_word_vec, n_layers, n_head, d_k, d_v, d_model, d_inner,
            trg_pad_idx, dropout=dropout, n_position=n_position, scale_emb=scale_emb,
        )
        self.trg_word_prj = nn.Linear(d_model, n_trg_vocab, bias=False)

        for name, parameter in self.named_parameters():
            # Jittor enumerates positional buffers alongside parameters.
            if name.endswith(".pos_table"):
                continue
            if parameter.ndim > 1:
                jt.init.xavier_uniform_(parameter)
            parameter.start_grad()
        if trg_emb_prj_weight_sharing:
            self.trg_word_prj.weight = self.decoder.trg_word_emb.weight
        if emb_src_trg_weight_sharing:
            self.encoder.src_word_emb.weight = self.decoder.trg_word_emb.weight

    def project(self, decoder_output):
        """Map [B, T, D] hidden states to [B, T, V] logits."""
        logits = self.trg_word_prj(decoder_output)
        return logits * (self.d_model ** -0.5) if self.scale_prj else logits

    def execute(self, src_seq, trg_seq):
        """Return [B, T, V] logits for source IDs and a shifted target prefix."""
        src_mask = get_pad_mask(src_seq, self.src_pad_idx)
        trg_mask = get_pad_mask(trg_seq, self.trg_pad_idx) & get_subsequent_mask(trg_seq)
        (memory,) = self.encoder(src_seq, src_mask)
        (output,) = self.decoder(trg_seq, trg_mask, memory, src_mask)
        return self.project(output)
