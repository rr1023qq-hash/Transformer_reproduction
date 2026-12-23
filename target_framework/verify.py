"""Compare a saved Base-A model in PyTorch and Jittor on the same Multi30k batch."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from . import configure_jittor
from .checkpoints import (
    BASELINE_CHECKPOINT,
    check_vocabulary,
    load_numpy_weights,
    read_pytorch_checkpoint,
)
from .data_pipeline import DEFAULT_DATA_DIR, Multi30k, PAD_IDX, SPLITS, pad_sequences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--split", choices=SPLITS, default="test_2016_flickr")
    parser.add_argument("--examples", type=int, default=4)
    args = parser.parse_args()
    if args.examples < 1:
        parser.error("--examples must be positive.")

    import torch

    jt = configure_jittor("cpu")
    from .transformer import Transformer, get_pad_mask, get_subsequent_mask

    snapshot = args.repo_root / "reports/original_reproduction/source_snapshot"
    sys.path.insert(0, str(snapshot.resolve()))
    from transformer.Models import Transformer as BaselineTransformer
    from transformer.Models import get_pad_mask as ref_pad_mask
    from transformer.Models import get_subsequent_mask as ref_subsequent_mask

    torch.set_num_threads(4)
    dataset = Multi30k(args.repo_root / DEFAULT_DATA_DIR)
    metadata, state = read_pytorch_checkpoint(args.repo_root / BASELINE_CHECKPOINT)
    check_vocabulary(metadata, dataset)
    config = metadata["model"]
    reference = BaselineTransformer(**config).eval()
    reference.load_state_dict(state)
    model = Transformer(**config)
    load_numpy_weights(model, {name: tensor.numpy() for name, tensor in state.items()})
    jit_count = sum(parameter.numel() for parameter in model.parameters() if not parameter.is_stop_grad())
    torch_count = sum(parameter.numel() for parameter in reference.parameters())
    if jit_count != torch_count:
        raise AssertionError(f"Trainable parameters differ: Jittor={jit_count}, PyTorch={torch_count}")
    model.eval()

    examples = dataset.load_split(args.split)[:args.examples]
    src = pad_sequences([example.src for example in examples])
    trg = pad_sequences([example.trg for example in examples])
    source, target = jt.array(src), jt.array(trg[:, :-1].copy())
    torch_source, torch_target = torch.from_numpy(src).long(), torch.from_numpy(trg[:, :-1]).long()
    src_mask = get_pad_mask(source, model.src_pad_idx)
    trg_mask = get_pad_mask(target, model.trg_pad_idx) & get_subsequent_mask(target)
    torch_src_mask = ref_pad_mask(torch_source, reference.src_pad_idx)
    torch_trg_mask = ref_pad_mask(torch_target, reference.trg_pad_idx) & ref_subsequent_mask(torch_target)
    np.testing.assert_array_equal(src_mask.numpy(), torch_src_mask.numpy())
    np.testing.assert_array_equal(trg_mask.numpy(), torch_trg_mask.numpy())

    with torch.inference_mode(), jt.no_grad():
        ref_logits = reference(torch_source, torch_target).numpy()
        ref_memory, ref_encoder_attention = reference.encoder(
            torch_source, torch_src_mask, return_attns=True,
        )
        ref_hidden, ref_decoder_attention, ref_cross_attention = reference.decoder(
            torch_target, torch_trg_mask, ref_memory, torch_src_mask, return_attns=True,
        )
        logits = model(source, target).numpy()
        memory, encoder_attention = model.encoder(source, src_mask, return_attns=True)
        hidden, decoder_attention, cross_attention = model.decoder(target, trg_mask, memory, src_mask, True)

    valid_src = src != PAD_IDX
    valid_prefix = trg[:, :-1] != PAD_IDX
    valid_targets = trg[:, 1:] != PAD_IDX
    absolute_errors = {}
    full_tensor_errors = {}

    def compare(name, actual, expected, valid_queries, atol=2e-4):
        if actual.shape != expected.shape:
            raise AssertionError(f"{name}: shape {actual.shape} differs from {expected.shape}.")
        if not np.isfinite(actual).all() or not np.isfinite(expected).all():
            raise AssertionError(f"{name} contains NaN or Inf.")
        full_tensor_errors[name] = float(np.max(np.abs(actual - expected)))
        if actual.ndim == 4:
            # Attention arrives as [B, H, Q, K]. Index each valid [B, Q] row.
            actual, expected = np.moveaxis(actual, 2, 1), np.moveaxis(expected, 2, 1)
        actual, expected = actual[valid_queries], expected[valid_queries]
        np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=atol, err_msg=name)
        absolute_errors[name] = float(np.max(np.abs(actual - expected)))

    compare("logits", logits, ref_logits.reshape(logits.shape), valid_targets)
    compare("encoder_hidden", memory.numpy(), ref_memory.numpy(), valid_src)
    compare("decoder_hidden", hidden.numpy(), ref_hidden.numpy(), valid_prefix)
    for name, jittor_layers, torch_layers, valid_queries in (
        ("encoder_self_attention", encoder_attention, ref_encoder_attention, valid_src),
        ("decoder_self_attention", decoder_attention, ref_decoder_attention, valid_prefix),
        ("decoder_cross_attention", cross_attention, ref_cross_attention, valid_prefix),
    ):
        for index, (actual, expected) in enumerate(zip(jittor_layers, torch_layers), start=1):
            compare(f"{name}.{index}", actual.numpy(), expected.numpy(), valid_queries, atol=5e-4)

    predicted = logits.argmax(axis=-1)[valid_targets]
    reference_ids = ref_logits.reshape(logits.shape).argmax(axis=-1)[valid_targets]
    np.testing.assert_array_equal(predicted, reference_ids)
    report = {
        "pytorch": torch.__version__,
        "jittor": jt.__version__,
        "checkpoint_epoch": metadata["epoch"],
        "split": args.split,
        "examples": len(examples),
        "logits_shape": list(logits.shape),
        "matching_top1_non_pad": int(valid_targets.sum()),
        "trainable_parameters": int(jit_count),
        "max_absolute_errors_non_pad": absolute_errors,
        "max_absolute_errors_all_positions": full_tensor_errors,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
