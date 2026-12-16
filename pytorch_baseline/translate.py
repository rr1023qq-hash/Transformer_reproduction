"""Translate processed Multi30k examples with the original beam search."""

import argparse

import torch
from tqdm import tqdm

from .data_pipeline import ParallelDataset, load_vocabularies, vocab_fingerprint
from .models.transformer import Transformer
from .models.translator import Translator
from .paths import PROCESSED_DATA_DIR, RESULTS_DIR, repository_path


def load_model(checkpoint_path, device, src_vocab, trg_vocab):
    # The old trainer stored an argparse.Namespace. Its narrowly scoped
    # allow-list entry keeps otherwise compatible checkpoints loadable.
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)

    settings = checkpoint['settings']
    if isinstance(settings, argparse.Namespace):
        settings = vars(settings)

    expected = {
        'src_vocab_size': len(src_vocab),
        'trg_vocab_size': len(trg_vocab),
        'src_pad_idx': src_vocab.pad_idx,
        'trg_pad_idx': trg_vocab.pad_idx,
    }
    for name, value in expected.items():
        if settings.get(name) != value:
            raise ValueError(f"Checkpoint {name} does not match the processed vocabulary.")

    fingerprint = settings.get('vocab_sha256')
    if fingerprint is not None and fingerprint != vocab_fingerprint(src_vocab, trg_vocab):
        raise ValueError("Checkpoint token indices do not match the processed vocabulary.")
    if settings['embs_share_weight'] and src_vocab.tokens != trg_vocab.tokens:
        raise ValueError("Shared source and target embeddings require identical token indices.")

    model = Transformer(
        expected['src_vocab_size'],
        expected['trg_vocab_size'],
        expected['src_pad_idx'],
        expected['trg_pad_idx'],
        trg_emb_prj_weight_sharing=settings['proj_share_weight'],
        emb_src_trg_weight_sharing=settings['embs_share_weight'],
        d_k=settings['d_k'],
        d_v=settings['d_v'],
        d_model=settings['d_model'],
        d_word_vec=settings['d_word_vec'],
        d_inner=settings['d_inner_hid'],
        n_layers=settings['n_layers'],
        n_head=settings['n_head'],
        dropout=settings['dropout'],
        scale_emb_or_prj=settings.get('scale_emb_or_prj', 'prj'),
    )
    model.load_state_dict(checkpoint['model'])
    return model.to(device)


def decode_prediction(predicted_ids, vocabulary):
    content_ids = []
    for token_id in predicted_ids:
        if token_id == vocabulary.eos_idx:
            break
        if token_id not in (vocabulary.bos_idx, vocabulary.pad_idx):
            content_ids.append(token_id)
    return ' '.join(vocabulary.decode(content_ids))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-model', '--model', required=True, type=repository_path, help='Model checkpoint path.')
    parser.add_argument(
        '-data_dir', '--data-dir', default=PROCESSED_DATA_DIR, type=repository_path,
        help='Directory containing the processed Multi30k test split and vocabularies.',
    )
    parser.add_argument(
        '-output', '--output', default=RESULTS_DIR / 'pred.txt', type=repository_path,
        help='UTF-8 prediction file with one tokenized sentence per line.',
    )
    parser.add_argument('-beam_size', '--beam-size', type=int, default=5)
    parser.add_argument('-max_seq_len', '--max-seq-len', type=int, default=100)
    parser.add_argument('-no_cuda', '--no-cuda', action='store_true')
    opt = parser.parse_args(argv)

    device = torch.device('cuda' if not opt.no_cuda and torch.cuda.is_available() else 'cpu')
    src_vocab, trg_vocab = load_vocabularies(opt.data_dir)
    if not 1 <= opt.beam_size <= len(trg_vocab):
        parser.error(f"-beam_size must be between 1 and {len(trg_vocab)}.")

    test_data = ParallelDataset(opt.data_dir, 'test_2016_flickr', src_vocab, trg_vocab)
    model = load_model(opt.model, device, src_vocab, trg_vocab)
    max_trg_positions = model.decoder.position_enc.pos_table.size(1)
    if not 3 <= opt.max_seq_len <= max_trg_positions:
        parser.error(f"-max_seq_len must be between 3 and {max_trg_positions}.")

    max_src_positions = model.encoder.position_enc.pos_table.size(1)
    if any(len(src_ids) > max_src_positions for src_ids, _ in test_data):
        parser.error(f"A test source sequence exceeds the model limit of {max_src_positions}.")

    translator = Translator(
        model=model,
        beam_size=opt.beam_size,
        max_seq_len=opt.max_seq_len,
        src_pad_idx=src_vocab.pad_idx,
        trg_pad_idx=trg_vocab.pad_idx,
        trg_bos_idx=trg_vocab.bos_idx,
        trg_eos_idx=trg_vocab.eos_idx,
    ).to(device)

    opt.output.parent.mkdir(parents=True, exist_ok=True)
    with opt.output.open('w', encoding='utf-8', newline='\n') as output:
        for src_ids, _ in tqdm(test_data, desc='Translation', unit='sentence'):
            source = torch.tensor([src_ids], dtype=torch.long, device=device)
            prediction = translator.translate_sentence(source)
            output.write(decode_prediction(prediction, trg_vocab) + '\n')

    print(f"Saved {len(test_data)} tokenized predictions to {opt.output}.")


if __name__ == '__main__':
    main()
