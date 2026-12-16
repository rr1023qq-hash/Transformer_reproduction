"""Score aligned Multi30k predictions with the fixed experiment A BLEU protocol."""

import argparse
import gzip
import json

from sacrebleu.metrics import BLEU

from .paths import repository_path


def read_lines(path):
    """Read plain UTF-8 or gzip-compressed UTF-8 without dropping blank rows."""
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        return stream.read().splitlines()


def detokenize(lines):
    """Apply the English spaCy-to-Moses cleanup recorded for experiment A."""
    from sacremoses import MosesDetokenizer

    suffixes = {"n't", 'n’t', '’s', '’m', '’re', '’ve', '’d', '’ll'}
    moses = MosesDetokenizer(lang='en')
    output = []
    for line in lines:
        tokens = []
        for token in line.split():
            if token in suffixes and tokens and tokens[-1][-1:].isalpha():
                tokens[-1] += token
            else:
                tokens.append(token)
        output.append(moses.detokenize(tokens, return_str=True, unescape=False))
    return output


def score_predictions(predictions, references):
    """Return single-reference, lowercase 13a BLEU-4 and its exact signature."""
    if not predictions or len(predictions) != len(references):
        raise ValueError('Predictions and references must have the same nonzero line count.')
    metric = BLEU(lowercase=True, tokenize='13a', smooth_method='exp', effective_order=False)
    result = metric.corpus_score(predictions, [references])
    return {
        'score': round(result.score, 6),
        'signature': str(metric.get_signature()),
        'lines': len(predictions),
        'prediction_tokens': result.sys_len,
        'reference_tokens': result.ref_len,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=repository_path, required=True)
    parser.add_argument('--references', type=repository_path, required=True)
    parser.add_argument('--tokenized', action='store_true', help='Detokenize spaCy predictions using Sacremoses 0.1.1.')
    parser.add_argument('--output', type=repository_path, help='Save scoring JSON to a new file.')
    options = parser.parse_args(argv)
    try:
        predictions = read_lines(options.predictions)
        if options.tokenized:
            predictions = detokenize(predictions)
        result = score_predictions(predictions, read_lines(options.references))
        text = json.dumps(result, ensure_ascii=False, indent=2)
        if options.output:
            options.output.parent.mkdir(parents=True, exist_ok=True)
            with options.output.open('x', encoding='utf-8', newline='\n') as stream:
                stream.write(text + '\n')
    except (OSError, ValueError, ModuleNotFoundError) as exc:
        parser.error(str(exc))
    print(text)


if __name__ == '__main__':
    main()
