"""Run one frozen Experiment A GPU decode, using only German source IDs."""

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys


PROJECT = Path.cwd().resolve()
OUT = PROJECT / "results" / "base-a"
RUNTIME = OUT / "_runtime"
PROCESSED = PROJECT / "data" / "processed"
CHECKPOINT = PROJECT / "checkpoints" / "base-a" / "model.chkpt"
CHECKPOINT_SHA256 = "16bb174cbfbd7d2de3f26bfe07093c33db0c4ce953d304535467960607afe96d"
SPLIT = "test_2016_flickr"
EXPECTED_ROWS = 1000
BEAM_SIZE = 4
MAX_SEQ_LEN = 100
ALPHA = 0.7


def digest(path):
    checksum = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    if Path(__file__).resolve().parent != RUNTIME or OUT.resolve() != OUT:
        raise RuntimeError("Start the frozen runner in the project root.")
    sys.path.insert(0, str(PROJECT))
    import torch
    from data_pipeline import ParallelDataset, load_vocabularies, vocab_fingerprint
    from transformer.Translator import Translator
    from translate import decode_prediction, load_model

    session_start = perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    tokenized = OUT / "pred.tokenized.en.txt"
    config_path = OUT / "inference_config.json"
    if tokenized.exists() or config_path.exists():
        raise FileExistsError("A completed decode already exists.")
    logs = PROJECT / "logs" / "base-a"
    lifecycle = read_json(logs / "lifecycle.json")
    epochs = [json.loads(line) for line in (logs / "epochs.jsonl").read_text(encoding="utf-8").splitlines()]
    best = min(epochs, key=lambda item: (item["val_loss"], -item["epoch"]))
    if lifecycle["state"] != "completed" or len(epochs) != 20 or best["epoch"] != 18:
        raise ValueError("The training ledger does not identify the completed epoch-18 model.")
    if lifecycle["checkpoint_sha256"] != CHECKPOINT_SHA256 or digest(CHECKPOINT) != CHECKPOINT_SHA256:
        raise ValueError("Checkpoint hash differs from the validated best model.")
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True, mmap=True)
    settings = checkpoint["settings"]
    expected = read_json(logs / "run_config.json")["expected_configuration"]
    if checkpoint["epoch"] != 17 or any(settings.get(key) != value for key, value in expected.items()):
        raise ValueError("Checkpoint epoch or model configuration mismatch.")
    del checkpoint

    if sys.version_info[:3] != (3, 10, 22) or torch.__version__ != "2.11.0+cu128":
        raise RuntimeError("Unexpected interpreter or PyTorch runtime.")
    if not torch.cuda.is_available() or "RTX 5060 Laptop GPU" not in torch.cuda.get_device_name(0):
        raise RuntimeError("The required RTX 5060 Laptop GPU is unavailable.")
    device = torch.device("cuda:0")
    vocab_src, vocab_trg = load_vocabularies(PROCESSED)
    fingerprint = vocab_fingerprint(vocab_src, vocab_trg)
    if fingerprint != settings["vocab_sha256"] or (len(vocab_src), len(vocab_trg)) != (5374, 4556):
        raise ValueError("Processed vocabulary differs from training.")
    test = ParallelDataset(PROCESSED, SPLIT, vocab_src, vocab_trg)
    if len(test) != EXPECTED_ROWS or test.line_numbers != list(range(1, EXPECTED_ROWS + 1)):
        raise ValueError("Unexpected test size or order.")

    load_start = perf_counter()
    model = load_model(CHECKPOINT, device, vocab_src, vocab_trg)
    search = Translator(model, BEAM_SIZE, MAX_SEQ_LEN, vocab_src.pad_idx, vocab_trg.pad_idx,
                        vocab_trg.bos_idx, vocab_trg.eos_idx).to(device)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if (search.alpha, search.beam_size, search.max_seq_len) != (ALPHA, BEAM_SIZE, MAX_SEQ_LEN):
        raise ValueError("Beam Search settings do not match the frozen protocol.")
    if count != 49187840 or model.training or not (
        model.decoder.trg_word_emb.weight is model.trg_word_prj.weight
        and model.encoder.scale_emb and model.decoder.scale_emb and not model.scale_prj
        and all(p.device == device and p.dtype == torch.float32 for p in model.parameters())
    ):
        raise ValueError("GPU model, precision, sharing or embedding scale mismatch.")
    torch.cuda.synchronize(device)
    load_seconds = perf_counter() - load_start
    torch.cuda.reset_peak_memory_stats(device)
    stats = {"empty": 0, "no_eos": 0, "max_length_sequences": 0,
             "lines_with_unk": 0, "unk_tokens": 0, "hypothesis_tokens": 0}

    print(f"Epoch 18, {count:,} parameters, {torch.cuda.get_device_name(0)}, beam {BEAM_SIZE}, "
          f"length {MAX_SEQ_LEN}, alpha {ALPHA}.", flush=True)
    with TemporaryDirectory(prefix="decode-", dir=RUNTIME) as temp:
        partial = Path(temp) / tokenized.name
        decode_start = perf_counter()
        with partial.open("w", encoding="utf-8", newline="\n") as stream, torch.inference_mode():
            for row, (source_ids, _) in enumerate(test, 1):
                source = torch.tensor([source_ids], dtype=torch.long, device=device)
                predicted = search.translate_sentence(source)
                if not predicted or any(not 0 <= token < len(vocab_trg) for token in predicted):
                    raise ValueError(f"Invalid beam IDs at test line {row}.")
                text = decode_prediction(predicted, vocab_trg)
                words = text.split()
                if any(token in {"<s>", "</s>", "<blank>", "<pad>"} for token in words):
                    raise ValueError(f"Structural special token at test line {row}.")
                stream.write(text + "\n")
                stats["empty"] += int(not text.strip())
                stats["no_eos"] += int(vocab_trg.eos_idx not in predicted)
                stats["max_length_sequences"] += int(len(predicted) == MAX_SEQ_LEN)
                unks = words.count("<unk>")
                stats["lines_with_unk"] += int(unks > 0)
                stats["unk_tokens"] += unks
                stats["hypothesis_tokens"] += len(words)
                if row % 100 == 0:
                    print(f"{row}/{EXPECTED_ROWS} after {perf_counter() - decode_start:.1f} s", flush=True)
            torch.cuda.synchronize(device)
        decode_seconds = perf_counter() - decode_start
        partial.replace(tokenized)

    payload = {
        "state": "decoded",
        "split": SPLIT,
        "dataset_direction": "de-en",
        "samples": len(test),
        "source_line_numbers": {"first": 1, "last": EXPECTED_ROWS, "contiguous": True},
        "checkpoint": {"path": "checkpoints/base-a/model.chkpt", "sha256": CHECKPOINT_SHA256,
                       "internal_epoch": 17, "epoch": 18, "validation_nll": best["val_loss"],
                       "validation_ppl": best["val_ppl"], "validation_accuracy_pct": best["val_accuracy_pct"],
                       "parameters": count, "settings": settings},
        "vocabulary": {"sha256": fingerprint, "de": len(vocab_src), "en": len(vocab_trg)},
        "decode": {"beam_size": BEAM_SIZE, "max_seq_len": MAX_SEQ_LEN, "alpha": ALPHA,
                   "decoder_input": "BOS then generated target IDs",
                   "implementation": "transformer.Translator.Translator",
                   "device": str(device), "gpu": torch.cuda.get_device_name(0), "dtype": "float32"},
        "versions": {"python": sys.version.split()[0], "torch": str(torch.__version__), "cuda": torch.version.cuda},
        "source_code_sha256": {name: digest(PROJECT / name) for name in ("translate.py", "transformer/Translator.py")},
        "started_utc": started_utc,
        "timings_seconds": {"load_model": load_seconds, "decode": decode_seconds,
                            "decode_process_wall": perf_counter() - session_start},
        "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated(device) / (1024 ** 2),
        "tokenized_diagnostics": stats,
        "tokenized_sha256": digest(tokenized),
    }
    config_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Decode complete: {EXPECTED_ROWS} hypotheses, {decode_seconds:.2f} s.", flush=True)


if __name__ == "__main__":
    main()
