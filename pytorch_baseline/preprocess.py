"""Prepare the official Multi30k Task 1 German-to-English text splits."""

import argparse
from collections import Counter
import gzip
import hashlib
from http.client import HTTPException
from itertools import zip_longest
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

import spacy

from .data_pipeline import SPECIAL_TOKENS, Vocabulary, vocab_fingerprint
from .paths import PROCESSED_DATA_DIR, RAW_DATA_DIR, repository_path


MULTI30K_COMMIT = '2cc0f2d7c615b60e07e2d51bb5edc004444d7e0e'
MULTI30K_FILES_URL = (
    'https://raw.githubusercontent.com/multi30k/dataset/'
    f'{MULTI30K_COMMIT}/data/task1/raw'
)
MULTI30K_ARCHIVE_URL = f'https://codeload.github.com/multi30k/dataset/zip/{MULTI30K_COMMIT}'
MULTI30K_ARCHIVE_DIR = f'dataset-{MULTI30K_COMMIT}/data/task1/raw'
SPLIT_ROWS = {'train': 29000, 'val': 1014, 'test_2016_flickr': 1000}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_raw_gzip(path, source, expected_rows):
    # Validate the compressed download before publishing its final filename.
    with TemporaryDirectory(prefix='.download-', dir=path.parent) as temp_dir:
        temporary = Path(temp_dir) / path.name
        with temporary.open('wb') as target:
            shutil.copyfileobj(source, target)
        with gzip.open(temporary, 'rt', encoding='utf-8') as text:
            rows = sum(1 for _ in text)
        if rows != expected_rows:
            raise ValueError(f'{path.name}: expected {expected_rows} rows, found {rows}')
        temporary.replace(path)


def download_from_archive(raw_dir, files):
    print(f'Downloading official archive from {MULTI30K_ARCHIVE_URL}', flush=True)
    with TemporaryDirectory(prefix='.archive-', dir=raw_dir) as temp_dir:
        archive_path = Path(temp_dir) / 'multi30k.zip'
        with urlopen(MULTI30K_ARCHIVE_URL, timeout=60) as response, archive_path.open('wb') as target:
            shutil.copyfileobj(response, target)
        with ZipFile(archive_path) as archive:
            for name, expected_rows in files:
                member = f'{MULTI30K_ARCHIVE_DIR}/{name}'
                if member not in archive.namelist():
                    raise ValueError(f'Official archive does not contain {member}')
                # Open only the specified gzip members. Do not extract the archive tree.
                with archive.open(member) as source:
                    write_raw_gzip(raw_dir / name, source, expected_rows)


def download_missing_files(raw_dir, files):
    acquisition = {}
    for index, (name, expected_rows) in enumerate(files):
        url = f'{MULTI30K_FILES_URL}/{name}'
        print(f'Downloading {name} from {url}', flush=True)
        try:
            with urlopen(url, timeout=12) as source:
                write_raw_gzip(raw_dir / name, source, expected_rows)
        except (URLError, TimeoutError, ConnectionError, HTTPException) as error:
            print(f'Direct download failed: {error}. Trying the official ZIP.', flush=True)
            remaining = files[index:]
            download_from_archive(raw_dir, remaining)
            acquisition.update({filename: 'official_archive' for filename, _ in remaining})
            break
        acquisition[name] = 'official_raw'
    return acquisition


def prepare_raw_files(raw_dir, download):
    required = [
        (f'{split}.{lang}.gz', expected_rows)
        for split, expected_rows in SPLIT_ROWS.items()
        for lang in ('de', 'en')
    ]
    missing = [(name, rows) for name, rows in required if not (raw_dir / name).is_file()]
    acquisition = {}
    if missing:
        if not download:
            raise FileNotFoundError(f'{raw_dir / missing[0][0]} is missing. Run with --download.')
        raw_dir.mkdir(parents=True, exist_ok=True)
        acquisition = download_missing_files(raw_dir, missing)

    files = {}
    for name, _ in required:
        path = raw_dir / name
        files[name] = {
            'official_url': f'{MULTI30K_FILES_URL}/{name}',
            'official_archive_member': f'{MULTI30K_ARCHIVE_DIR}/{name}',
            'acquisition': acquisition.get(name, 'existing_file'),
            'sha256': sha256_file(path),
            'bytes': path.stat().st_size,
        }
    return files


def get_tokenizer(lang, model_name):
    if model_name is None:
        nlp = spacy.blank(lang)
        name = f'spacy.blank({lang})'
        version = spacy.__version__
    else:
        nlp = spacy.load(model_name)
        if nlp.lang != lang:
            raise ValueError(f'{model_name} is a {nlp.lang} model, expected {lang}')
        name = model_name
        version = nlp.meta.get('version')
    return nlp.tokenizer, {'name': name, 'version': version}


def tokenize(text, tokenizer, keep_case):
    tokens = [token.text for token in tokenizer(text)]
    return tokens if keep_case else [token.lower() for token in tokens]


def read_split(raw_dir, split, tokenizers, max_len, keep_case):
    src_path = raw_dir / f'{split}.de.gz'
    trg_path = raw_dir / f'{split}.en.gz'
    rows = empty = too_long = 0
    examples = []
    with gzip.open(src_path, 'rt', encoding='utf-8') as src_file, gzip.open(
        trg_path, 'rt', encoding='utf-8'
    ) as trg_file:
        for rows, (src, trg) in enumerate(zip_longest(src_file, trg_file), start=1):
            if src is None or trg is None:
                raise ValueError(f'{split}: German and English row counts differ at line {rows}')
            src, trg = src.strip(), trg.strip()
            if not src or not trg:
                empty += 1
                continue
            src_tokens = tokenize(src, tokenizers[0], keep_case)
            trg_tokens = tokenize(trg, tokenizers[1], keep_case)
            if len(src_tokens) > max_len or len(trg_tokens) > max_len:
                too_long += 1
                continue
            examples.append((rows, src_tokens, trg_tokens))

    expected_rows = SPLIT_ROWS[split]
    if rows != expected_rows:
        raise ValueError(f'{split}: expected {expected_rows} aligned rows, found {rows}')
    if not examples:
        raise ValueError(f'{split}: no examples remain after filtering')
    return examples, {
        'raw_rows': rows,
        'kept': len(examples),
        'empty': empty,
        'too_long': too_long,
    }


def make_vocabularies(training_examples, min_freq, share_vocab):
    counts = Counter(), Counter()
    for _, src, trg in training_examples:
        counts[0].update(src)
        counts[1].update(trg)

    token_lists = []
    for counter in counts:
        # Match the old vocabulary sort: descending frequency, then alphabetical.
        words = sorted(
            (word for word, count in counter.items()
             if count >= min_freq and word not in SPECIAL_TOKENS),
            key=lambda word: (-counter[word], word),
        )
        token_lists.append([*SPECIAL_TOKENS, *words])

    src_tokens, trg_tokens = token_lists
    if share_vocab:
        # The old shared vocabulary kept target IDs, then appended source-only words.
        target_words = set(trg_tokens)
        trg_tokens.extend(token for token in src_tokens if token not in target_words)
        shared = Vocabulary(trg_tokens)
        return shared, shared
    return Vocabulary(src_tokens), Vocabulary(trg_tokens)


def write_json(path, value):
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def write_processed(output_dir, examples, vocabularies, metadata):
    output_dir.mkdir(parents=True, exist_ok=True)
    src_vocab, trg_vocab = vocabularies
    with TemporaryDirectory(prefix='.preprocess-', dir=output_dir) as work_dir:
        stage = Path(work_dir)
        write_json(stage / 'vocab.json', {
            'version': 1,
            'vocab': {'src': list(src_vocab.tokens), 'trg': list(trg_vocab.tokens)},
        })
        names = ['vocab.json']
        for split, pairs in examples.items():
            name = f'{split}.jsonl'
            with (stage / name).open('w', encoding='utf-8', newline='\n') as stream:
                for line, src, trg in pairs:
                    record = {'src': src_vocab.encode(src), 'trg': trg_vocab.encode(trg), 'line': line}
                    stream.write(json.dumps(record, separators=(',', ':')) + '\n')
            names.append(name)

        # Publish the manifest after its data so readers can check file integrity.
        metadata['processed_files'] = {name: sha256_file(stage / name) for name in names}
        write_json(stage / 'metadata.json', metadata)
        for name in (*names, 'metadata.json'):
            (stage / name).replace(output_dir / name)


def preprocess(args):
    raw_files = prepare_raw_files(args.raw_dir, args.download)
    src_tokenizer, src_info = get_tokenizer('de', args.src_model)
    trg_tokenizer, trg_info = get_tokenizer('en', args.trg_model)
    examples, split_stats = {}, {}
    for split in SPLIT_ROWS:
        examples[split], split_stats[split] = read_split(
            args.raw_dir, split, (src_tokenizer, trg_tokenizer), args.max_len, args.keep_case
        )

    vocabularies = make_vocabularies(examples['train'], args.min_freq, args.share_vocab)
    src_vocab, trg_vocab = vocabularies
    metadata = {
        'version': 1,
        'dataset': 'Multi30k Task 1',
        'direction': 'de-en',
        'official_commit': MULTI30K_COMMIT,
        'official_archive_url': MULTI30K_ARCHIVE_URL,
        'raw_files': raw_files,
        'splits': split_stats,
        'spacy_version': spacy.__version__,
        'tokenizers': {'de': src_info, 'en': trg_info},
        'settings': {
            'max_tokens_before_bos_eos': args.max_len,
            'min_frequency': args.min_freq,
            'keep_case': args.keep_case,
            'share_vocab': args.share_vocab,
        },
        'vocab_sizes': {'src': len(src_vocab), 'trg': len(trg_vocab)},
        'vocab_sha256': vocab_fingerprint(src_vocab, trg_vocab),
        'special_token_ids': {token: index for index, token in enumerate(SPECIAL_TOKENS)},
    }
    write_processed(args.output_dir, examples, vocabularies, metadata)
    for split, stats in split_stats.items():
        print(
            f'{split}: {stats["kept"]}/{stats["raw_rows"]} pairs kept '
            f'(empty={stats["empty"]}, too long={stats["too_long"]})'
        )
    print(f'Vocabulary sizes: de={len(src_vocab)}, en={len(trg_vocab)}')
    print(f'Processed data saved to {args.output_dir}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=repository_path, default=RAW_DATA_DIR)
    parser.add_argument('--output-dir', '--processed-dir', type=repository_path, default=PROCESSED_DATA_DIR)
    parser.add_argument('--download', action='store_true', help='download missing official gzip files')
    parser.add_argument('--src-model', help='installed German spaCy model (default: blank German tokenizer)')
    parser.add_argument('--trg-model', help='installed English spaCy model (default: blank English tokenizer)')
    parser.add_argument('--max-len', '-max_len', type=int, default=100, help='token limit before BOS/EOS')
    parser.add_argument('--min-freq', '-min_word_count', type=int, default=3)
    parser.add_argument('--keep-case', '-keep_case', action='store_true')
    parser.add_argument('--share-vocab', '-share_vocab', action='store_true')
    args = parser.parse_args(argv)
    if not 1 <= args.max_len <= 198:
        parser.error('--max-len must be between 1 and 198 for the 200-position model')
    if args.min_freq < 1:
        parser.error('--min-freq must be at least 1')
    try:
        preprocess(args)
    except (OSError, EOFError, ValueError, BadZipFile, HTTPException) as error:
        parser.exit(1, f'{parser.prog}: {error}\n')


if __name__ == '__main__':
    main()
