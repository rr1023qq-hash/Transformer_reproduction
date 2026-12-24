"""Checks for the Jittor Transformer and its training/checkpoint path."""

from pathlib import Path
import os
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

os.environ.setdefault("nvcc_path", "")

import jittor as jt
import numpy as np

from target_framework.checkpoints import load_jittor_model, write_checkpoint
from target_framework.models.modules import ScaledDotProductAttention
from target_framework.models.sublayers import LayerNorm
from target_framework.train import token_loss
from target_framework.transformer import Transformer


def tiny_configuration():
    return {
        "n_src_vocab": 17,
        "n_trg_vocab": 19,
        "src_pad_idx": 0,
        "trg_pad_idx": 0,
        "d_word_vec": 12,
        "d_model": 12,
        "d_inner": 24,
        "n_layers": 2,
        "n_head": 2,
        "d_k": 4,
        "d_v": 3,
        "dropout": 0.1,
        "n_position": 12,
        "trg_emb_prj_weight_sharing": True,
        "emb_src_trg_weight_sharing": False,
        "scale_emb_or_prj": "emb",
    }


class TransformerTests(unittest.TestCase):
    def setUp(self):
        jt.flags.use_cuda = 0
        jt.set_global_seed(7)

    def test_attention_obeys_mask_including_an_empty_row(self):
        attention = ScaledDotProductAttention(temperature=2, attn_dropout=0)
        query = jt.zeros((1, 2, 2, 4))
        keys = jt.zeros((1, 2, 3, 4))
        values = jt.ones((1, 2, 3, 5))
        mask = jt.array([[[[True, False, True], [False, False, False]]]])
        output, weights = attention(query, keys, values, mask)
        self.assertEqual(tuple(output.shape), (1, 2, 2, 5))
        np.testing.assert_allclose(weights.numpy()[0, 0], [[0.5, 0, 0.5], [0, 0, 0]])
        np.testing.assert_array_equal(output.numpy()[0, 1, 1], np.zeros(5))

    def test_target_causality_and_source_padding(self):
        model = Transformer(**tiny_configuration()).eval()
        source = jt.array([[2, 4, 3, 0], [2, 5, 6, 3]])
        target = jt.array([[2, 7, 8], [2, 9, 0]])
        logits = model(source, target).numpy()
        self.assertEqual(logits.shape, (2, 3, 19))
        self.assertTrue(np.isfinite(logits).all())
        changed = jt.array([[2, 7, 11], [2, 9, 10]])
        np.testing.assert_allclose(model(source, changed).numpy()[:, :2], logits[:, :2], atol=3e-5)
        padded = jt.concat([source, jt.zeros((2, 2), dtype="int32")], dim=1)
        np.testing.assert_allclose(model(padded, target).numpy(), logits, atol=3e-5)

    def test_layer_norm_uses_stable_variance(self):
        offsets = np.array([[-2, -1, 1, 2]], dtype=np.float32)
        result = LayerNorm(4, eps=1e-6)(jt.array(4096 + offsets)).numpy()
        np.testing.assert_allclose(result, offsets / np.sqrt(2.5 + 1e-6), atol=1e-6)

    def test_padding_row_has_a_gradient_only_through_the_tied_projection(self):
        model = Transformer(**tiny_configuration())
        weight = model.decoder.trg_word_emb.weight
        self.assertIs(weight, model.trg_word_prj.weight)
        looked_up = model.decoder.trg_word_emb(jt.array([[0, 4, 0]])).sum()
        grad = jt.grad(looked_up, weight).numpy()
        np.testing.assert_array_equal(grad[0], np.zeros(12))
        np.testing.assert_array_equal(grad[4], np.ones(12))
        projection = model.project(jt.ones((1, 1, 12))).sum()
        np.testing.assert_array_equal(jt.grad(projection, weight).numpy()[0], np.ones(12))
        self.assertTrue(model.encoder.position_enc.pos_table.is_stop_grad())

    def test_smoothed_loss_matches_formula_and_ignores_pad(self):
        scores = np.array([[[0.2, -0.1, 0.8], [2.0, 1.0, 0.0]]], dtype=np.float32)
        labels = jt.array([[2, 0]])
        log_probs = scores[0, 0] - np.log(np.exp(scores[0, 0]).sum())
        expected = -(0.9 * log_probs[2] + 0.05 * log_probs[:2].sum())
        actual = token_loss(jt.array(scores), labels, pad_idx=0, smoothing=0.1).item()
        self.assertAlmostEqual(actual, float(expected), places=6)

    def test_optimizer_step_and_checkpoint_round_trip(self):
        config = tiny_configuration()
        model = Transformer(**config)
        source = jt.array([[2, 4, 3, 0], [2, 5, 6, 3]])
        target = jt.array([[2, 7, 3, 0], [2, 9, 10, 3]])
        weight = model.decoder.trg_word_emb.weight
        before = weight.numpy().copy()
        loss = token_loss(model(source, target[:, :-1]), target[:, 1:], 0, smoothing=0.1)
        self.assertTrue(np.isfinite(loss.item()))
        optimizer = jt.optim.Adam(model.parameters(), lr=1e-3)
        optimizer.step(loss)
        after = weight.numpy()
        self.assertTrue(np.isfinite(after).all())
        self.assertGreater(np.max(np.abs(after - before)), 0)

        model.eval()
        expected = model(source, target[:, :-1]).numpy()
        dataset = SimpleNamespace(vocab_sha256="test", src_tokens=range(17), trg_tokens=range(19))
        metadata = {"model": config, "vocab_sha256": "test", "epoch": 1}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.npz"
            write_checkpoint(path, metadata, model.state_dict(to="numpy"))
            restored = load_jittor_model(path, dataset).eval()
            actual = restored(source, target[:, :-1]).numpy()
        self.assertIs(restored.trg_word_prj.weight, restored.decoder.trg_word_emb.weight)
        np.testing.assert_allclose(actual, expected, atol=3e-5)
