"""Decode Multi30k with Jittor beam search and optionally score corpus BLEU."""

import argparse
import gzip
from pathlib import Path

import numpy as np

from . import configure_jittor
from .checkpoints import JITTOR_CHECKPOINT, load_jittor_model
from .data_pipeline import BOS_IDX, DEFAULT_DATA_DIR, EOS_IDX, PAD_IDX, SPLITS, Multi30k, pad_sequences


def beam_search(model, source, beam_size=4, max_length=100, alpha=0.7):
    """Return decoded ID lists for right-padded source IDs in [B, S].

    Stop each sample when every beam contains EOS. Use the first EOS for the
    length penalty, matching the Base-A inference recipe.
    """
    import jittor as jt
    from jittor import nn

    from .transformer import get_pad_mask, get_subsequent_mask

    source_mask = get_pad_mask(source, model.src_pad_idx)
    (memory,) = model.encoder(source, source_mask)
    outputs = [[] for _ in range(source.shape[0])]
    active = np.arange(source.shape[0])
    prefixes = np.full((len(active), 1, 1), BOS_IDX, dtype=np.int32)
    scores = np.zeros((len(active), 1), dtype=np.float32)

    for length in range(1, max_length):
        active_count, beam_count, _ = prefixes.shape
        prefix_ids = jt.array(prefixes.reshape(-1, length))
        beam_memory = memory.repeat_interleave(beam_count, dim=0)
        beam_mask = source_mask.repeat_interleave(beam_count, dim=0)
        (hidden,) = model.decoder(prefix_ids, get_subsequent_mask(prefix_ids), beam_memory, beam_mask)
        log_probs = nn.log_softmax(model.project(hidden[:, -1]), dim=-1).numpy()
        vocab_size = log_probs.shape[-1]
        candidates = log_probs.reshape(active_count, beam_count, vocab_size) + scores[:, :, None]
        candidates = candidates.reshape(active_count, -1)

        best = np.argpartition(-candidates, beam_size - 1, axis=1)[:, :beam_size]
        candidate_scores = np.take_along_axis(candidates, best, axis=1)
        order = np.argsort(-candidate_scores, axis=1, kind="stable")
        best = np.take_along_axis(best, order, axis=1)
        scores = np.take_along_axis(candidate_scores, order, axis=1)
        parents, next_ids = np.divmod(best, vocab_size)
        history = np.take_along_axis(prefixes, parents[:, :, None], axis=1)
        prefixes = np.concatenate((history, next_ids[:, :, None].astype(np.int32)), axis=2)

        eos = prefixes == EOS_IDX
        has_eos = eos.any(axis=2)
        finished = has_eos.all(axis=1)
        for row in np.flatnonzero(finished | (length + 1 == max_length)):
            lengths = np.where(has_eos[row], eos[row].argmax(axis=1) + 1, length + 1)
            best_beam = np.argmax(scores[row] / lengths ** alpha) if finished[row] else 0
            outputs[active[row]] = prefixes[row, best_beam, :lengths[best_beam]].tolist()

        if finished.all() or length + 1 == max_length:
            break
        if finished.any():
            kept = np.flatnonzero(~finished)
            active, prefixes, scores = active[kept], prefixes[kept], scores[kept]
            kept_ids = jt.array(kept.astype(np.int32))
            memory, source_mask = memory[kept_ids], source_mask[kept_ids]
    return outputs


def prediction_tokens(ids, vocabulary):
    return [vocabulary[index] for index in ids if index not in (BOS_IDX, EOS_IDX, PAD_IDX)]


def score_bleu(predictions, examples, raw_reference):
    from sacrebleu.metrics import BLEU
    from sacremoses import MosesDetokenizer

    suffixes = {"n't", "n’t", "’s", "’m", "’re", "’ve", "’d", "’ll"}
    moses = MosesDetokenizer(lang="en")
    detokenized = []
    for tokens in predictions:
        words = []
        for token in tokens:
            if token in suffixes and words and words[-1][-1:].isalpha():
                words[-1] += token
            else:
                words.append(token)
        detokenized.append(moses.detokenize(words, return_str=True, unescape=False))
    with gzip.open(raw_reference, "rt", encoding="utf-8") as reference_file:
        raw_lines = reference_file.read().splitlines()
    references = [raw_lines[example.line - 1] for example in examples]
    metric = BLEU(lowercase=True, tokenize="13a")
    score = metric.corpus_score(detokenized, [references]).score
    return score, str(metric.get_signature())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--checkpoint", type=Path, default=JITTOR_CHECKPOINT)
    parser.add_argument("--split", choices=SPLITS, default="test_2016_flickr")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--beam-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--bleu", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.beam_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Batch size, beam size and limit must be positive.")
    jt = configure_jittor(args.device)
    dataset = Multi30k(args.data_dir)
    if args.beam_size > len(dataset.trg_tokens):
        parser.error("Beam size exceeds the target vocabulary.")
    examples = dataset.load_split(args.split)[:args.limit]
    model = load_jittor_model(args.checkpoint, dataset).eval()
    if not 2 <= args.max_length <= model.decoder.position_enc.pos_table.shape[1]:
        parser.error("Use a maximum length between 2 and the checkpoint's positional capacity.")

    predictions = []
    with jt.no_grad():
        for offset in range(0, len(examples), args.batch_size):
            batch = examples[offset:offset + args.batch_size]
            source = jt.array(pad_sequences([example.src for example in batch]))
            sequences = beam_search(model, source, args.beam_size, args.max_length)
            predictions.extend(prediction_tokens(ids, dataset.trg_tokens) for ids in sequences)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(" ".join(tokens) + "\n" for tokens in predictions), encoding="utf-8")
    print(f"Translated {len(predictions)} samples from {args.split} to {args.output}", flush=True)
    if args.bleu:
        reference = args.data_dir.parent / "raw" / f"{args.split}.en.gz"
        score, signature = score_bleu(predictions, examples, reference)
        print(f"BLEU = {score:.6f} on {len(predictions)} samples")
        print(signature)


if __name__ == "__main__":
    main()
