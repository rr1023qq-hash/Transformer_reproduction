"""Train the Jittor Transformer with the baseline Multi30k recipe."""

import argparse
from itertools import islice
import math
from pathlib import Path

import numpy as np

from . import configure_jittor
from .checkpoints import write_checkpoint
from .data_pipeline import DEFAULT_DATA_DIR, Multi30k, PAD_IDX, iter_batches


def token_loss(logits, labels, pad_idx, smoothing=0.0):
    """Sum the next-token loss over the non-PAD labels in [B, T]."""
    import jittor as jt
    from jittor import nn

    vocabulary_size = logits.shape[-1]
    flat_logits = logits.reshape(-1, vocabulary_size)
    flat_labels = labels.reshape(-1)
    log_probs = nn.log_softmax(flat_logits, dim=-1)
    gold = log_probs[jt.arange(flat_labels.numel()), flat_labels]
    if smoothing:
        other = (log_probs.sum(-1) - gold) / (vocabulary_size - 1)
        gold = (1.0 - smoothing) * gold + smoothing * other
    return -jt.where(flat_labels != pad_idx, gold, 0.0).sum()


def run_epoch(model, batches, update=None):
    """Return loss per non-PAD token, accuracy, and the number of batches."""
    import jittor as jt

    loss_sum = correct = tokens = steps = 0
    for source, target in batches:
        # Compute reporting metrics from the actual logits on the host.
        # Jittor CUDA argmax/integer reductions can return invalid values on
        # some toolchain/device combinations; the training loss stays native.
        label_ids = target[:, 1:]
        keep = label_ids != model.trg_pad_idx
        source, target = jt.array(source), jt.array(target)
        labels = target[:, 1:]
        logits = model(source, target[:, :-1])
        loss = token_loss(logits, labels, model.trg_pad_idx, smoothing=0.1 if update else 0.0)
        predicted_ids = logits.numpy().argmax(axis=-1)
        correct += int(np.count_nonzero((predicted_ids == label_ids) & keep))
        tokens += int(np.count_nonzero(keep))
        batch_loss = float(loss.item())
        if not math.isfinite(batch_loss):
            raise FloatingPointError("Non-finite translation loss.")
        loss_sum += batch_loss
        steps += 1
        if update is not None:
            update(loss)
    return loss_sum / tokens, correct / tokens, steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path,
                        default=Path("target_framework/models/checkpoints/jittor-trained/model.npz"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--d-inner", type=int, default=2048)
    parser.add_argument("--n-head", type=int, default=8)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=4000)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--max-val-batches", type=int)
    args = parser.parse_args()
    for key in ("epochs", "batch_size", "d_model", "d_inner", "n_head", "n_layers", "warmup",
                "max_train_batches", "max_val_batches"):
        value = getattr(args, key)
        if value is not None and value < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive.")
    if args.d_model % args.n_head or not 0 <= args.dropout < 1:
        parser.error("Use a d-model divisible by n-head and a dropout in [0, 1).")
    jt = configure_jittor(args.device)
    from .transformer import Transformer

    jt.set_global_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dataset = Multi30k(args.data_dir)
    train_set, val_set = dataset.load_split("train"), dataset.load_split("val")
    head_dim = args.d_model // args.n_head
    config = {
        "n_src_vocab": len(dataset.src_tokens),
        "n_trg_vocab": len(dataset.trg_tokens),
        "src_pad_idx": PAD_IDX,
        "trg_pad_idx": PAD_IDX,
        "d_word_vec": args.d_model,
        "d_model": args.d_model,
        "d_inner": args.d_inner,
        "n_layers": args.n_layers,
        "n_head": args.n_head,
        "d_k": head_dim,
        "d_v": head_dim,
        "dropout": args.dropout,
        "n_position": 200,
        "trg_emb_prj_weight_sharing": True,
        "emb_src_trg_weight_sharing": False,
        "scale_emb_or_prj": "emb",
    }
    model = Transformer(**config)
    parameters = [parameter for parameter in model.parameters() if not parameter.is_stop_grad()]
    optimizer = jt.optim.Adam(parameters, lr=0.0, betas=(0.9, 0.98), eps=1e-9)

    step = 0

    def update(loss):
        nonlocal step
        step += 1
        optimizer.lr = args.d_model ** -0.5 * min(step ** -0.5, step * args.warmup ** -1.5)
        optimizer.step(loss)

    best_val_loss = math.inf
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_batches = islice(iter_batches(train_set, args.batch_size, rng), args.max_train_batches)
        train_loss, train_acc, train_steps = run_epoch(model, train_batches, update)
        model.eval()
        val_batches = islice(iter_batches(val_set, args.batch_size), args.max_val_batches)
        with jt.no_grad():
            val_loss, val_acc, val_steps = run_epoch(model, val_batches)
        print(
            f"epoch={epoch} train_batches={train_steps} train_loss={train_loss:.6f} "
            f"train_accuracy={train_acc:.4%} val_batches={val_steps} "
            f"val_loss={val_loss:.6f} val_accuracy={val_acc:.4%}",
            flush=True,
        )
        if val_loss <= best_val_loss:
            best_val_loss = val_loss
            metadata = {"model": config, "vocab_sha256": dataset.vocab_sha256, "epoch": epoch}
            write_checkpoint(args.output, metadata, model.state_dict(to="numpy"))
    print(f"Best validation checkpoint: {args.output}")


if __name__ == "__main__":
    main()
