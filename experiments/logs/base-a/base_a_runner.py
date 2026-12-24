"""Run the approved Experiment A and persist its monitoring evidence."""

from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback

ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = ROOT / "logs" / "base-a"
CHECKPOINT_DIR = ROOT / "checkpoints" / "base-a"
CHECKPOINT = CHECKPOINT_DIR / "model.chkpt"
EPOCHS = 20
STEPS_PER_EPOCH = 454
PARAMETER_COUNT = 49187840

ARGS = [
    "-data_dir", "data/processed",
    "-output_dir", "logs/base-a",
    "-checkpoint_dir", "checkpoints/base-a",
    "-save_mode", "best",
    "-b", "64", "-epoch", "20",
    "-seed", "1",
    "-d_model", "512", "-d_inner_hid", "2048",
    "-n_layers", "6", "-n_head", "8",
    "-d_k", "64", "-d_v", "64",
    "-dropout", "0.1", "-label_smoothing",
    "-warmup", "4000", "-lr_mul", "1",
    "-proj_share_weight", "-scale_emb_or_prj", "emb",
]

EXPECTED = {
    "data_dir": "data/processed", "output_dir": "logs/base-a",
    "checkpoint_dir": "checkpoints/base-a", "save_mode": "best",
    "batch_size": 64, "epoch": 20, "seed": 1,
    "d_model": 512, "d_word_vec": 512, "d_inner_hid": 2048, "n_layers": 6,
    "n_head": 8, "d_k": 64, "d_v": 64, "dropout": 0.1,
    "label_smoothing": True, "n_warmup_steps": 4000, "lr_mul": 1.0,
    "proj_share_weight": True, "embs_share_weight": False, "scale_emb_or_prj": "emb",
    "no_cuda": False, "cuda": True,
    "src_vocab_size": 5374, "trg_vocab_size": 4556, "src_pad_idx": 0, "trg_pad_idx": 0,
    "vocab_sha256": "b7e9a9510315e5be77621b50c884e4f7a02c3d466818122405130130a97703e4",
}


def require(condition, description):
    if not condition:
        raise RuntimeError(description)


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def run():
    import torch
    from torch.nn.utils import get_total_norm
    from torch.optim.optimizer import register_optimizer_step_pre_hook

    import train

    require(sys.version_info[:3] == (3, 10, 22), "Unexpected Python runtime.")
    require(torch.__version__ == "2.11.0+cu128" and torch.version.cuda == "12.8", "Unexpected CUDA build.")
    require(torch.cuda.is_available(), "CUDA is unavailable.")
    device_name = torch.cuda.get_device_name()
    require("RTX 5060 Laptop GPU" in device_name, f"Unexpected GPU: {device_name}")
    require(torch.get_default_dtype() == torch.float32, "Default dtype is not float32.")
    free, total = torch.cuda.mem_get_info()
    require(free >= 3.25 * 2**30, f"Insufficient available CUDA memory: {free / 2**20:.1f} MiB.")
    require(not any(CHECKPOINT_DIR.iterdir()), "Checkpoint directory is not empty.")
    require(not (LOG_DIR / "train.log").exists(), "Training log already exists.")
    require(not (LOG_DIR / "valid.log").exists(), "Validation log already exists.")
    require(not (LOG_DIR / "epochs.jsonl").exists(), "Epoch monitor log already exists.")

    originals = train.train_epoch, train.eval_epoch, torch.save
    original_train_epoch, original_eval_epoch, original_save = originals
    count = 0
    best_epoch = None
    best_nll = math.inf
    current = None

    details = {
        "run_id": "base-a",
        "pid": os.getpid(),
        "started_at_utc": now(),
        "command": [str(sys.executable), "-u", "-B", "train.py", *ARGS],
        "versions": {"python": sys.version.split()[0], "pytorch": torch.__version__, "cuda": torch.version.cuda},
        "device": device_name,
        "cuda_free_mib_at_start": free / 2**20,
        "cuda_total_mib_at_start": total / 2**20,
        "precision": "float32",
        "data_manifest_sha256": sha256(ROOT / "data/processed/metadata.json"),
        "source_sha256": {
            path.relative_to(ROOT).as_posix(): sha256(path)
            for path in [ROOT / "train.py", ROOT / "data_pipeline.py", *sorted((ROOT / "transformer").glob("*.py"))]
        },
        "expected_configuration": EXPECTED,
        "gradients": "All trainable Adam gradients, global L2 norm checked before every update.",
        "checkpoint": "Original validation selection with atomic file replacement and per-epoch verification.",
    }
    write_json(LOG_DIR / "run_config.json", details)
    write_json(LOG_DIR / "lifecycle.json", {"state": "running", "pid": os.getpid(), "started_at_utc": details["started_at_utc"]})
    print(f"Run base-a started at {details['started_at_utc']} on {device_name}.", flush=True)

    def observe_gradients(optimizer, _args, _kwargs):
        require(current is not None, "An optimizer update occurred outside a monitored training epoch.")
        grads = [parameter.grad for group in optimizer.param_groups for parameter in group["params"]
                 if parameter.requires_grad]
        require(grads and all(gradient is not None for gradient in grads), "Missing trainable gradients.")
        norm = float(get_total_norm(grads, norm_type=2.0, foreach=True))
        if not math.isfinite(norm):
            current["gradient_nonfinite"] += 1
            raise RuntimeError(f"Non-finite gradient norm ahead of update {count + current['epoch_updates'] + 1}.")
        current["epoch_updates"] += 1
        current["gradient_min"] = min(current["gradient_min"], norm)
        current["gradient_max"] = max(current["gradient_max"], norm)
        current["gradient_sum"] += norm
        current["gradient_zero"] += int(norm == 0)
        step = count + current["epoch_updates"]
        expected_lr = (512 ** -0.5) * min(step ** -0.5, step * 4000 ** -1.5)
        require(all(math.isclose(group["lr"], expected_lr, rel_tol=1e-12) for group in optimizer.param_groups),
                f"Unexpected Noam learning rate at optimizer update {step}.")
        current["lr"] = optimizer.param_groups[0]["lr"]

    def save_checkpoint(obj, path, *args, **kwargs):
        if not isinstance(path, (str, os.PathLike)) or Path(path).resolve() != CHECKPOINT:
            return original_save(obj, path, *args, **kwargs)
        partial_path = CHECKPOINT.with_suffix(".partial")
        with partial_path.open("xb") as temporary:
            try:
                original_save(obj, temporary, *args, **kwargs)
                temporary.flush()
                os.fsync(temporary.fileno())
            except BaseException:
                temporary.close()
                partial_path.unlink(missing_ok=True)
                raise
        try:
            partial_path.replace(CHECKPOINT)
        except BaseException:
            partial_path.unlink(missing_ok=True)
            raise

    def summarize_epoch(handle):
        nonlocal best_epoch, best_nll, count, current
        if current is None:
            return
        epoch_seconds = perf_counter() - current["started"]
        epoch = current["epoch"]
        require("val_loss" in current, "Validation did not finish after the prior training epoch.")
        require(current["epoch_updates"] == STEPS_PER_EPOCH, "Unexpected updates in the epoch.")
        count += current["epoch_updates"]
        improved = current["val_loss"] <= best_nll
        if improved:
            best_nll, best_epoch = current["val_loss"], epoch
        require(CHECKPOINT.is_file(), "The best checkpoint is missing.")
        checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True, mmap=True)
        saved_epoch = checkpoint["epoch"] + 1
        require(saved_epoch == best_epoch, f"Checkpoint epoch {saved_epoch} does not match lowest validation NLL.")
        require(checkpoint["settings"]["vocab_sha256"] == EXPECTED["vocab_sha256"], "Checkpoint vocabulary mismatch.")
        require(bool(checkpoint["model"]), "Checkpoint contains no model tensors.")
        del checkpoint
        record = {key: value for key, value in current.items() if key not in ("started", "gradient_sum")}
        record.update({
            "epoch_seconds": epoch_seconds,
            "gradient_mean": current["gradient_sum"] / current["epoch_updates"],
            "optimizer_steps": count,
            "best_epoch": best_epoch,
            "best_val_loss": best_nll,
            "checkpoint_epoch": saved_epoch,
            "checkpoint_bytes": CHECKPOINT.stat().st_size,
            "is_best": improved,
            "cuda_peak_alloc_mib": torch.cuda.max_memory_allocated() / 2**20,
            "cuda_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
            "cuda_free_mib": torch.cuda.mem_get_info()[0] / 2**20,
            "finished_at_utc": now(),
        })
        handle.write(json.dumps(record, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
        print(f"MONITOR epoch {epoch}/{EPOCHS}: train loss={record['train_loss']:.6f}, "
              f"val NLL={record['val_loss']:.6f}, LR={record['lr']:.9g}, "
              f"epoch seconds={epoch_seconds:.2f}, finite gradients={record['epoch_updates']}, "
              f"zero gradients={record['gradient_zero']}, best epoch={best_epoch}.", flush=True)
        current = None

    with (LOG_DIR / "epochs.jsonl").open("x", encoding="utf-8", newline="\n") as epoch_log:
        def monitored_train_epoch(model, training, optimizer, opt, device, smoothing):
            nonlocal current
            first = current is None and count == 0
            summarize_epoch(epoch_log)
            epoch = count // STEPS_PER_EPOCH + 1
            if first:
                require(all(getattr(opt, key) == value for key, value in EXPECTED.items()), "Training parameters differ from the approved plan.")
                frozen = optimizer._optimizer
                require(isinstance(frozen, torch.optim.Adam), "Optimizer is not Adam.")
                require(all(group["betas"] == (0.9, 0.98) and group["eps"] == 1e-9
                            for group in frozen.param_groups), "Adam numerics differ from the approved plan.")
                params = list(model.parameters())
                require(sum(p.numel() for p in params if p.requires_grad) == PARAMETER_COUNT, "Model parameter count mismatch.")
                require(all(p.device.type == "cuda" and p.dtype == torch.float32 for p in params), "Model is not CUDA FP32.")
                require(model.decoder.trg_word_emb.weight is model.trg_word_prj.weight, "Target output projection is not tied.")
                require(model.encoder.scale_emb and model.decoder.scale_emb and not model.scale_prj, "Incorrect embedding scaling.")
                require(model.encoder.src_word_emb.weight is not model.decoder.trg_word_emb.weight, "Unexpected source/target weight tying.")
                require(len(training.dataset) == 29000 and len(training) == STEPS_PER_EPOCH, "Training data size mismatch.")
                details["trainable_parameters"] = PARAMETER_COUNT
                write_json(LOG_DIR / "run_config.json", details)
                print(f"Verified training configuration and {PARAMETER_COUNT:,} unique trainable parameters.", flush=True)
            torch.cuda.reset_peak_memory_stats()
            current = {
                "epoch": epoch, "started": perf_counter(), "epoch_updates": 0,
                "gradient_min": math.inf, "gradient_max": 0.0, "gradient_sum": 0.0,
                "gradient_zero": 0, "gradient_nonfinite": 0,
            }
            loss, accuracy = original_train_epoch(model, training, optimizer, opt, device, smoothing)
            require(math.isfinite(loss) and math.isfinite(accuracy), f"Non-finite training metrics at epoch {epoch}.")
            current.update(train_loss=loss, train_ppl=math.exp(min(loss, 100)), train_accuracy_pct=100 * accuracy,
                           train_seconds=perf_counter() - current["started"])
            return loss, accuracy

        def monitored_eval_epoch(model, validation, device, opt):
            require(len(validation.dataset) == 1014 and len(validation) == 16, "Validation data size mismatch.")
            start = perf_counter()
            loss, accuracy = original_eval_epoch(model, validation, device, opt)
            require(math.isfinite(loss) and math.isfinite(accuracy), f"Non-finite validation metrics at epoch {current['epoch']}.")
            current.update(val_loss=loss, val_ppl=math.exp(min(loss, 100)), val_accuracy_pct=100 * accuracy,
                           val_seconds=perf_counter() - start)
            return loss, accuracy

        sys.argv = [str(ROOT / "train.py"), *ARGS]
        train.train_epoch, train.eval_epoch, torch.save = monitored_train_epoch, monitored_eval_epoch, save_checkpoint
        hook = register_optimizer_step_pre_hook(observe_gradients)
        try:
            start = perf_counter()
            train.main()
            summarize_epoch(epoch_log)
            wall = perf_counter() - start
            require(count == EPOCHS * STEPS_PER_EPOCH, "Unexpected final optimizer step count.")
            summary = {
                "state": "completed", "pid": os.getpid(), "run_id": "base-a",
                "started_at_utc": details["started_at_utc"], "finished_at_utc": now(),
                "total_wall_seconds": wall, "epochs": EPOCHS, "optimizer_steps": count,
                "trainable_parameters": PARAMETER_COUNT, "best_epoch": best_epoch, "best_val_loss": best_nll,
                "checkpoint_sha256": sha256(CHECKPOINT),
            }
            write_json(LOG_DIR / "lifecycle.json", summary)
            print(f"Run complete: {count} optimizer updates, best epoch {best_epoch}, wall seconds {wall:.2f}.", flush=True)
        finally:
            hook.remove()
            train.train_epoch, train.eval_epoch, torch.save = originals


if __name__ == "__main__":
    require(Path.cwd().resolve() == ROOT, "Launch the experiment from its project root.")
    sys.path.insert(0, str(ROOT))
    with (LOG_DIR / "terminal.log").open("x", encoding="utf-8", buffering=1, newline="") as terminal:
        with redirect_stdout(terminal), redirect_stderr(terminal):
            try:
                run()
            except BaseException as exc:
                traceback.print_exc()
                write_json(LOG_DIR / "lifecycle.json", {
                    "state": "failed", "pid": os.getpid(), "failed_at_utc": now(),
                    "error_type": type(exc).__name__, "message": str(exc),
                })
                sys.exit(1)
