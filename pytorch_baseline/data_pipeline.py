"""Multi30k vocabulary, token-ID records, and PyTorch collation."""

import hashlib
import io
import json
from pathlib import Path
from typing import NamedTuple

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .models.constants import BOS_WORD, EOS_WORD, PAD_WORD, UNK_WORD


SPECIAL_TOKENS = (PAD_WORD, UNK_WORD, BOS_WORD, EOS_WORD)
SPLITS = ("train", "val", "test_2016_flickr")


class Vocabulary:
    """Ordered tokens with fixed special-token IDs shared across splits."""

    pad_idx, unk_idx, bos_idx, eos_idx = range(len(SPECIAL_TOKENS))

    def __init__(self, tokens):
        self.tokens = tuple(tokens)
        if self.tokens[:len(SPECIAL_TOKENS)] != SPECIAL_TOKENS:
            raise ValueError("Vocabulary must start with PAD, UNK, BOS, and EOS in that order.")
        if any(not isinstance(token, str) or not token for token in self.tokens):
            raise ValueError("Vocabulary entries must be nonempty strings.")
        if len(set(self.tokens)) != len(self.tokens):
            raise ValueError("Vocabulary contains duplicate tokens.")
        self.stoi = {token: index for index, token in enumerate(self.tokens)}

    def __len__(self):
        return len(self.tokens)

    def encode(self, tokens):
        ids = [self.bos_idx]
        for token in tokens:
            index = self.stoi.get(token, self.unk_idx)
            # Treat literal boundary/padding spellings in raw text as ordinary unknowns.
            ids.append(index if index >= len(SPECIAL_TOKENS) else self.unk_idx)
        ids.append(self.eos_idx)
        return ids

    def decode(self, ids):
        tokens = []
        for index in ids:
            if not 0 <= index < len(self):
                raise ValueError(f"Token ID out of vocabulary range: {index}")
            tokens.append(self.tokens[index])
        return tokens


def _read_processed_file(path, vocabulary_fingerprint=None):
    metadata_path = path.with_name("metadata.json")
    try:
        with metadata_path.open(encoding="utf-8") as handle:
            metadata = json.load(handle)
    except FileNotFoundError as exc:
        raise ValueError(f"{metadata_path}: preprocess the dataset before loading it.") from exc

    checksums = metadata.get("processed_files") if isinstance(metadata, dict) else None
    if not isinstance(checksums, dict) or path.name not in checksums:
        raise ValueError(f"{metadata_path}: no checksum for {path.name}.")
    if vocabulary_fingerprint is not None and metadata.get("vocab_sha256") != vocabulary_fingerprint:
        raise ValueError(f"{path}: split and vocabulary belong to different preprocessing outputs.")

    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != checksums[path.name]:
        raise ValueError(f"{path}: checksum mismatch. Regenerate the processed data.")
    return content


def load_vocabularies(processed_dir):
    path = Path(processed_dir) / "vocab.json"
    payload = json.loads(_read_processed_file(path))
    vocabularies = payload.get("vocab") if isinstance(payload, dict) else None
    if not isinstance(vocabularies, dict) or payload.get("version") != 1:
        raise ValueError(f"{path}: expected vocabulary format version 1.")
    if not all(isinstance(vocabularies.get(language), list) for language in ("src", "trg")):
        raise ValueError(f"{path}: expected separate src and trg token lists.")
    return Vocabulary(vocabularies["src"]), Vocabulary(vocabularies["trg"])


def vocab_fingerprint(src_vocab, trg_vocab):
    """Identify exact token-to-ID mappings independently of JSON formatting."""
    tokens = {"src": src_vocab.tokens, "trg": trg_vocab.tokens}
    encoded = json.dumps(tokens, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ParallelDataset(Dataset):
    """Read a split of aligned, unpadded source and target token IDs."""

    def __init__(self, processed_dir, split, src_vocab, trg_vocab):
        if split not in SPLITS:
            raise ValueError(f"Unknown split: {split}")
        path = Path(processed_dir) / f"{split}.jsonl"
        self.examples = []
        self.line_numbers = []
        previous_line = 0
        content = _read_processed_file(path, vocab_fingerprint(src_vocab, trg_vocab))
        with io.BytesIO(content) as handle:
            for record_number, line in enumerate(handle, 1):
                try:
                    record = json.loads(line)
                    original_line = record["line"]
                    src_ids = record["src"]
                    trg_ids = record["trg"]
                    if type(original_line) is not int or original_line <= previous_line:
                        raise ValueError("original line numbers must be strictly increasing")
                    self._check_sequence(src_ids, src_vocab, "src")
                    self._check_sequence(trg_ids, trg_vocab, "trg")
                except (ValueError, TypeError, KeyError) as exc:
                    raise ValueError(f"{path}, record {record_number}: {exc}") from exc
                self.examples.append((src_ids, trg_ids))
                self.line_numbers.append(original_line)
                previous_line = original_line
        if not self.examples:
            raise ValueError(f"{path}: no examples after preprocessing.")

    @staticmethod
    def _check_sequence(ids, vocabulary, side):
        if not isinstance(ids, list) or len(ids) < 3:
            raise ValueError(f"{side} requires a nonempty token sequence with two boundaries")
        if any(type(index) is not int or not 0 <= index < len(vocabulary) for index in ids):
            raise ValueError(f"{side} has a non-integer or out-of-range token ID")
        if ids[0] != vocabulary.bos_idx or ids[-1] != vocabulary.eos_idx:
            raise ValueError(f"{side} requires BOS and EOS boundaries")
        reserved = {vocabulary.pad_idx, vocabulary.bos_idx, vocabulary.eos_idx}
        if any(index in reserved for index in ids[1:-1]):
            raise ValueError(f"{side} contains padding or a misplaced boundary")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


class Batch(NamedTuple):
    src: torch.Tensor
    trg: torch.Tensor


def collate_parallel(batch, src_pad_idx, trg_pad_idx):
    """Produce right-padded [batch, sequence] integer tensors."""
    src, trg = zip(*batch)
    src_tensors = [torch.tensor(ids, dtype=torch.long) for ids in src]
    trg_tensors = [torch.tensor(ids, dtype=torch.long) for ids in trg]
    return Batch(
        src=pad_sequence(src_tensors, batch_first=True, padding_value=src_pad_idx),
        trg=pad_sequence(trg_tensors, batch_first=True, padding_value=trg_pad_idx),
    )
