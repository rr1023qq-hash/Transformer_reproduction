"""Read baseline weights and persist Jittor-compatible NumPy checkpoints."""

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


BASELINE_CHECKPOINT = Path("pytorch_baseline/models/checkpoints/base-a/model.chkpt")
JITTOR_CHECKPOINT = Path("target_framework/models/checkpoints/base-a/model.npz")
METADATA_FIELD = "__metadata__"
BASELINE_SETTINGS = {
    "n_src_vocab": "src_vocab_size",
    "n_trg_vocab": "trg_vocab_size",
    "src_pad_idx": "src_pad_idx",
    "trg_pad_idx": "trg_pad_idx",
    "d_word_vec": "d_word_vec",
    "d_model": "d_model",
    "d_inner": "d_inner_hid",
    "n_layers": "n_layers",
    "n_head": "n_head",
    "d_k": "d_k",
    "d_v": "d_v",
    "dropout": "dropout",
    "trg_emb_prj_weight_sharing": "proj_share_weight",
    "emb_src_trg_weight_sharing": "embs_share_weight",
}


def read_pytorch_checkpoint(path):
    """Read the baseline's model configuration and CPU tensors using PyTorch."""
    import torch

    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    settings = checkpoint["settings"]
    if isinstance(settings, argparse.Namespace):
        settings = vars(settings)
    state = checkpoint["model"]
    config = {name: settings[baseline] for name, baseline in BASELINE_SETTINGS.items()}
    config["n_position"] = state["encoder.position_enc.pos_table"].shape[1]
    config["scale_emb_or_prj"] = settings.get("scale_emb_or_prj", "prj")
    metadata = {
        "model": config,
        "vocab_sha256": settings["vocab_sha256"],
        "epoch": int(checkpoint["epoch"]) + 1,
    }
    return metadata, state


def write_checkpoint(path, metadata, arrays):
    """Write an atomic NPZ checkpoint containing only JSON and numeric arrays."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as temporary:
            temporary_path = Path(temporary.name)
            np.savez(temporary, **{METADATA_FIELD: json.dumps(metadata), **arrays})
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_numpy_weights(model, arrays):
    """Load matching float32 arrays, checking names, shapes, and shared weights."""
    import jittor as jt

    expected = model.state_dict()
    # PyTorch serializes all names for shared weights. Jittor may serialize one.
    bindings = {
        **expected,
        "encoder.src_word_emb.weight": model.encoder.src_word_emb.weight,
        "decoder.trg_word_emb.weight": model.decoder.trg_word_emb.weight,
        "trg_word_prj.weight": model.trg_word_prj.weight,
    }
    extra = set(arrays) - set(bindings)
    if extra:
        raise ValueError(f"Unexpected checkpoint keys: {', '.join(sorted(extra))}")

    by_parameter = {}
    for name in arrays:
        value, parameter = arrays[name], bindings[name]
        if value.shape != tuple(parameter.shape) or value.dtype != np.float32:
            raise ValueError(f"{name}: expected float32 {tuple(parameter.shape)}, got {value.dtype} {value.shape}.")
        identity = id(parameter)
        if identity in by_parameter and not np.array_equal(by_parameter[identity], value):
            raise ValueError(f"{name}: checkpoint entries for a shared weight disagree.")
        by_parameter[identity] = value

    missing = [name for name, parameter in expected.items() if id(parameter) not in by_parameter]
    if missing:
        raise ValueError(f"Missing checkpoint keys: {', '.join(sorted(missing))}")
    for parameter in expected.values():
        trainable = not parameter.is_stop_grad()
        parameter.update(jt.array(by_parameter[id(parameter)]))
        if trainable:
            parameter.start_grad()


def check_vocabulary(metadata, dataset):
    from .data_pipeline import PAD_IDX

    if metadata["vocab_sha256"] != dataset.vocab_sha256:
        raise ValueError("Checkpoint and dataset use different token-to-ID mappings.")
    config = metadata["model"]
    expected = (len(dataset.src_tokens), len(dataset.trg_tokens), PAD_IDX, PAD_IDX)
    actual = tuple(config[key] for key in ("n_src_vocab", "n_trg_vocab", "src_pad_idx", "trg_pad_idx"))
    if actual != expected:
        raise ValueError(f"Checkpoint vocabulary sizes and PAD indices {actual} must match {expected}.")
    if config["emb_src_trg_weight_sharing"] and dataset.src_tokens != dataset.trg_tokens:
        raise ValueError("Shared embeddings require the same ordered source and target vocabulary.")


def load_jittor_model(path, dataset):
    from .transformer import Transformer

    with np.load(path, allow_pickle=False) as contents:
        metadata = json.loads(contents[METADATA_FIELD].item())
        check_vocabulary(metadata, dataset)
        model = Transformer(**metadata["model"])
        arrays = {name: contents[name] for name in contents.files if name != METADATA_FIELD}
        load_numpy_weights(model, arrays)
    return model


def main():
    parser = argparse.ArgumentParser(description="Convert the baseline .chkpt to a Jittor-readable .npz.")
    parser.add_argument("--input", type=Path, default=BASELINE_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=JITTOR_CHECKPOINT)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Choose an output path different from the PyTorch checkpoint.")
    metadata, state = read_pytorch_checkpoint(args.input)
    write_checkpoint(args.output, metadata, {name: tensor.numpy() for name, tensor in state.items()})
    print(f"Saved epoch {metadata['epoch']} weights to {args.output}")


if __name__ == "__main__":
    main()
