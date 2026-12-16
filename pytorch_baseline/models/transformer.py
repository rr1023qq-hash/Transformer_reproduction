"""Transformer model and batch-first mask helpers."""

import torch
from torch import nn

from .decoder import Decoder
from .encoder import Encoder


def get_pad_mask(seq, pad_idx):
    """Return the [B, 1, L] mask with True for non-pad keys."""
    return (seq != pad_idx).unsqueeze(-2)


def get_subsequent_mask(seq):
    """Return the [1, L, L] mask with True on and below the diagonal."""
    len_s = seq.size(1)
    subsequent_mask = (1 - torch.triu(
        torch.ones((1, len_s, len_s), device=seq.device), diagonal=1)).bool()
    return subsequent_mask


class Transformer(nn.Module):
    ''' A sequence to sequence model with attention mechanism. '''

    def __init__(
            self, n_src_vocab, n_trg_vocab, src_pad_idx, trg_pad_idx,
            d_word_vec=512, d_model=512, d_inner=2048,
            n_layers=6, n_head=8, d_k=64, d_v=64, dropout=0.1, n_position=200,
            trg_emb_prj_weight_sharing=True, emb_src_trg_weight_sharing=True,
            scale_emb_or_prj='prj'):

        super().__init__()

        self.src_pad_idx, self.trg_pad_idx = src_pad_idx, trg_pad_idx

        # In section 3.4 of paper "Attention Is All You Need", there is such detail:
        # "In our model, we share the same weight matrix between the two
        # embedding layers and the pre-softmax linear transformation...
        # In the embedding layers, we multiply those weights by \sqrt{d_model}".
        #
        # Options here:
        #   'emb': multiply \sqrt{d_model} to embedding output
        #   'prj': multiply (\sqrt{d_model} ^ -1) to linear projection output
        #   'none': no multiplication

        assert scale_emb_or_prj in ['emb', 'prj', 'none']
        scale_emb = (scale_emb_or_prj == 'emb') if trg_emb_prj_weight_sharing else False
        self.scale_prj = (scale_emb_or_prj == 'prj') if trg_emb_prj_weight_sharing else False
        self.d_model = d_model

        self.encoder = Encoder(
            n_src_vocab=n_src_vocab, n_position=n_position,
            d_word_vec=d_word_vec, d_model=d_model, d_inner=d_inner,
            n_layers=n_layers, n_head=n_head, d_k=d_k, d_v=d_v,
            pad_idx=src_pad_idx, dropout=dropout, scale_emb=scale_emb)

        self.decoder = Decoder(
            n_trg_vocab=n_trg_vocab, n_position=n_position,
            d_word_vec=d_word_vec, d_model=d_model, d_inner=d_inner,
            n_layers=n_layers, n_head=n_head, d_k=d_k, d_v=d_v,
            pad_idx=trg_pad_idx, dropout=dropout, scale_emb=scale_emb)

        self.trg_word_prj = nn.Linear(d_model, n_trg_vocab, bias=False)

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

        assert d_model == d_word_vec, \
        'To facilitate the residual connections, \
         the dimensions of all module outputs shall be the same.'

        if trg_emb_prj_weight_sharing:
            # Share the weight between target word embedding & last dense layer
            self.trg_word_prj.weight = self.decoder.trg_word_emb.weight

        if emb_src_trg_weight_sharing:
            self.encoder.src_word_emb.weight = self.decoder.trg_word_emb.weight

    def encode(self, src, src_mask=None):
        """Encode source IDs [B, S] as memory [B, S, D]."""
        if src_mask is None:
            src_mask = get_pad_mask(src, self.src_pad_idx)
        return self.encoder(self.encoder.embed(src), src_mask)

    def decode(self, tgt, memory, tgt_mask=None, src_mask=None):
        """Decode target IDs [B, T] against source memory [B, S, D]."""
        if tgt_mask is None:
            tgt_mask = get_pad_mask(tgt, self.trg_pad_idx) & get_subsequent_mask(tgt)
        return self.decoder(self.decoder.embed(tgt), memory, tgt_mask, src_mask)

    def forward(self, src, tgt):
        """Return [B, T, V] logits for source and teacher-forced target IDs."""
        src_mask = get_pad_mask(src, self.src_pad_idx)
        tgt_mask = get_pad_mask(tgt, self.trg_pad_idx) & get_subsequent_mask(tgt)
        memory = self.encode(src, src_mask)
        logits = self.trg_word_prj(self.decode(tgt, memory, tgt_mask, src_mask))
        if self.scale_prj:
            logits *= self.d_model ** -0.5
        return logits
