"""Read the baseline's preprocessed Multi30k German-English data."""

import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np


DEFAULT_DATA_DIR = Path("pytorch_baseline/data/processed")
SPECIAL_TOKENS = ("<blank>", "<unk>", "<s>", "</s>")
PAD_IDX, UNK_IDX, BOS_IDX, EOS_IDX = range(len(SPECIAL_TOKENS))
SPLITS = ("train", "val", "test_2016_flickr")


class Example(NamedTuple):
    src: list[int]
    trg: list[int]
    line: int


class Multi30k:
    def __init__(self, data_dir=DEFAULT_DATA_DIR):
        self.root = Path(data_dir)
        self.metadata = json.loads((self.root / "metadata.json").read_text(encoding="utf-8"))
        vocabulary = json.loads(self._read("vocab.json"))
        if vocabulary.get("version") != 1:
            raise ValueError("Expected Multi30k vocabulary version 1.")
        self.src_tokens = self._check_vocabulary(vocabulary["vocab"]["src"], "src")
        self.trg_tokens = self._check_vocabulary(vocabulary["vocab"]["trg"], "trg")
        token_map = {"src": self.src_tokens, "trg": self.trg_tokens}
        encoded = json.dumps(token_map, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.vocab_sha256 = hashlib.sha256(encoded).hexdigest()
        if self.metadata.get("vocab_sha256") != self.vocab_sha256:
            raise ValueError("The vocabulary token IDs differ from the dataset metadata.")

    def _read(self, filename):
        path = self.root / filename
        data = path.read_bytes()
        expected = self.metadata["processed_files"].get(filename)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"{path}: checksum differs from metadata.json.")
        return data

    @staticmethod
    def _check_vocabulary(tokens, language):
        if not isinstance(tokens, list) or tuple(tokens[:4]) != SPECIAL_TOKENS:
            raise ValueError(f"{language} vocabulary must start with PAD, UNK, BOS, EOS.")
        if any(not isinstance(token, str) or not token for token in tokens):
            raise ValueError(f"{language} vocabulary requires nonempty string tokens.")
        if len(tokens) != len(set(tokens)):
            raise ValueError(f"{language} vocabulary has duplicate tokens.")
        return tuple(tokens)

    @staticmethod
    def _check_sequence(ids, size, side):
        if not isinstance(ids, list) or len(ids) < 3 or ids[0] != BOS_IDX or ids[-1] != EOS_IDX:
            raise ValueError(f"{side} requires a nonempty sequence between BOS and EOS.")
        if any(type(index) is not int or not 0 <= index < size for index in ids):
            raise ValueError(f"{side} contains an invalid token ID.")
        if any(index in (PAD_IDX, BOS_IDX, EOS_IDX) for index in ids[1:-1]):
            raise ValueError(f"{side} contains an interior boundary or PAD.")

    def load_split(self, split):
        if split not in SPLITS:
            raise ValueError(f"Unknown Multi30k split: {split}")
        filename = f"{split}.jsonl"
        examples = []
        previous_line = 0
        for position, raw in enumerate(self._read(filename).splitlines(), start=1):
            try:
                row = json.loads(raw)
                example = Example(row["src"], row["trg"], row["line"])
                if type(example.line) is not int or example.line <= previous_line:
                    raise ValueError("Source line numbers must increase strictly.")
                self._check_sequence(example.src, len(self.src_tokens), "src")
                self._check_sequence(example.trg, len(self.trg_tokens), "trg")
            except (KeyError, ValueError, TypeError) as error:
                raise ValueError(f"{self.root / filename}, record {position}: {error}") from error
            examples.append(example)
            previous_line = example.line
        if not examples:
            raise ValueError(f"{self.root / filename} has no records.")
        return examples


def pad_sequences(sequences):
    """Right-pad a nonempty list of sequences to [B, L] using baseline PAD=0."""
    ids = np.full((len(sequences), max(map(len, sequences))), PAD_IDX, dtype=np.int32)
    for row, sequence in enumerate(sequences):
        ids[row, :len(sequence)] = sequence
    return ids


def iter_batches(examples, batch_size, rng=None):
    """Yield right-padded source and target ID arrays."""
    indices = np.arange(len(examples))
    if rng is not None:
        rng.shuffle(indices)
    for offset in range(0, len(indices), batch_size):
        batch = [examples[index] for index in indices[offset:offset + batch_size]]
        yield pad_sequences([example.src for example in batch]), pad_sequences(
            [example.trg for example in batch],
        )
