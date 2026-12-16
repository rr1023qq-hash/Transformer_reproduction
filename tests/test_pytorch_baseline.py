"""CPU checks for the shared Transformer interfaces and training semantics."""

import unittest

import torch
from torch.nn import functional as F

from pytorch_baseline.data_pipeline import collate_parallel
from pytorch_baseline.models.attention import MultiHeadAttention
from pytorch_baseline.models.decoder import Decoder
from pytorch_baseline.models.embedding import Embedding
from pytorch_baseline.models.encoder import Encoder
from pytorch_baseline.models.transformer import Transformer, get_pad_mask, get_subsequent_mask
from pytorch_baseline.train import cal_loss, patch_trg


class TransformerBaselineTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def make_model(self, src_vocab_size=11, share_embeddings=False):
        return Transformer(
            n_src_vocab=src_vocab_size,
            n_trg_vocab=13,
            src_pad_idx=0,
            trg_pad_idx=0,
            d_word_vec=8,
            d_model=8,
            d_inner=16,
            n_layers=1,
            n_head=2,
            d_k=4,
            d_v=4,
            dropout=0.0,
            n_position=12,
            trg_emb_prj_weight_sharing=True,
            emb_src_trg_weight_sharing=share_embeddings,
            scale_emb_or_prj="emb",
        )

    def test_padding_and_causal_masks(self):
        source = torch.tensor([[2, 4, 3, 0], [2, 5, 6, 3]])
        expected_padding = torch.tensor([[[True, True, True, False]], [[True, True, True, True]]])
        padding = get_pad_mask(source, pad_idx=0)
        torch.testing.assert_close(padding, expected_padding)

        expected_causal = torch.tensor([[[True, False, False, False],
                                          [True, True, False, False],
                                          [True, True, True, False],
                                          [True, True, True, True]]])
        causal = get_subsequent_mask(source)
        torch.testing.assert_close(causal, expected_causal)
        torch.testing.assert_close((padding & causal)[0, -1], expected_padding[0, 0])

    def test_attention_excludes_masked_keys(self):
        attention = MultiHeadAttention(n_head=2, d_model=8, d_k=4, d_v=4, dropout=0.0).eval()
        query = torch.randn(2, 3, 8)
        key = torch.randn(2, 4, 8)
        value = torch.randn(2, 4, 8)
        mask = torch.tensor([[[True, False, True, False]], [[False, True, False, True]]])

        with torch.no_grad():
            output, weights = attention(query, key, value, mask)
            blocked = ~mask.transpose(1, 2)
            changed, _ = attention(query, key + 100 * blocked, value - 100 * blocked, mask)

        self.assertEqual(output.shape, (2, 3, 8))
        self.assertEqual(weights.shape, (2, 2, 3, 4))
        self.assertTrue(torch.isfinite(output).all().item())
        torch.testing.assert_close(weights.sum(dim=-1), torch.ones(2, 2, 3))
        blocked_weights = weights.masked_select(~mask.unsqueeze(1))
        torch.testing.assert_close(blocked_weights, torch.zeros_like(blocked_weights))
        torch.testing.assert_close(output, changed)

    def test_encoder_and_decoder_accept_features(self):
        model = self.make_model().eval()
        self.assertIsInstance(model.encoder, Encoder)
        self.assertIsInstance(model.decoder, Decoder)
        src_features = torch.randn(2, 4, 8)
        tgt_features = torch.randn(2, 3, 8)
        src_mask = torch.ones(2, 1, 4, dtype=torch.bool)
        tgt_mask = torch.ones(1, 3, 3, dtype=torch.bool).tril()

        with torch.no_grad():
            memory = model.encoder(src_features, src_mask=src_mask)
            output = model.decoder(tgt_features, memory, tgt_mask=tgt_mask, src_mask=src_mask)
            unmasked_memory = model.encoder(src_features)
            unmasked_output = model.decoder(tgt_features, unmasked_memory)

        self.assertEqual(memory.shape, (2, 4, 8))
        self.assertEqual(output.shape, (2, 3, 8))
        torch.testing.assert_close(memory, unmasked_memory)
        self.assertEqual(unmasked_output.shape, output.shape)
        self.assertTrue(torch.isfinite(memory).all().item())
        self.assertTrue(torch.isfinite(output).all().item())

    def test_transformer_logits_do_not_see_future_tokens(self):
        model = self.make_model().eval()
        src = torch.tensor([[2, 4, 3, 0]])
        tgt = torch.tensor([[2, 5, 3]])
        changed = torch.tensor([[2, 5, 10]])

        with torch.no_grad():
            original_logits = model(src, tgt)
            changed_logits = model(src, changed)

        self.assertEqual(original_logits.shape, (1, 3, 13))
        torch.testing.assert_close(original_logits[:, :2], changed_logits[:, :2])

    def test_shared_embedding_configuration(self):
        model = self.make_model(src_vocab_size=13, share_embeddings=True)
        self.assertIs(model.encoder.src_word_emb.weight, model.decoder.trg_word_emb.weight)
        self.assertIs(model.decoder.trg_word_emb.weight, model.trg_word_prj.weight)

    def test_embedding_uses_team_scaling_by_default(self):
        embedding = Embedding(11, 8, padding_idx=0)
        ids = torch.tensor([[2, 4, 3]])
        torch.testing.assert_close(embedding(ids), embedding.weight[ids] * (8 ** 0.5))

    def test_collation_teacher_forcing_and_backward(self):
        batch = collate_parallel(
            [([2, 4, 3], [2, 7, 3]), ([2, 5, 6, 3], [2, 8, 9, 3])],
            src_pad_idx=0,
            trg_pad_idx=0,
        )
        torch.testing.assert_close(batch.src, torch.tensor([[2, 4, 3, 0], [2, 5, 6, 3]]))
        target_input, labels = patch_trg(batch.trg)
        torch.testing.assert_close(target_input, torch.tensor([[2, 7, 3], [2, 8, 9]]))
        torch.testing.assert_close(labels, torch.tensor([7, 3, 0, 8, 9, 3]))

        model = self.make_model()
        self.assertIs(model.decoder.trg_word_emb.weight, model.trg_word_prj.weight)
        self.assertIsNot(model.encoder.src_word_emb.weight, model.decoder.trg_word_emb.weight)
        logits = model(batch.src, target_input)
        self.assertEqual(logits.shape, (2, 3, 13))
        self.assertTrue(torch.isfinite(logits).all().item())

        flattened = logits.flatten(0, 1)
        expected = F.cross_entropy(flattened, labels, ignore_index=0, reduction="sum")
        torch.testing.assert_close(cal_loss(flattened, labels, trg_pad_idx=0), expected)

        valid = labels != 0
        smoothed = cal_loss(flattened, labels, trg_pad_idx=0, smoothing=True)
        without_padding = cal_loss(flattened[valid], labels[valid], trg_pad_idx=0, smoothing=True)
        torch.testing.assert_close(smoothed, without_padding)
        self.assertTrue(torch.isfinite(smoothed).item())
        smoothed.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
