"""Align and detokenize the frozen predictions, then run the one corpus BLEU score."""

from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import gzip
import json
import re
import subprocess
import sys


PROJECT = Path.cwd().resolve()
OUT = PROJECT / "results" / "base-a"
RUNTIME = OUT / "_runtime"
PROCESSED = PROJECT / "data" / "processed"
RAW = PROJECT / "data" / "raw"
SPLIT = "test_2016_flickr"
STRUCTURAL = re.compile(r"</?s>|<blank>|<pad>")
ATTACH_SPACY_SUFFIX = {"n't", "n’t", "’s", "’m", "’re", "’ve", "’d", "’ll"}
SIGNATURE = "nrefs:1|case:lc|eff:no|tok:13a|smooth:exp|version:2.6.0"
CONFIG_PATH = OUT / "inference_config.json"


def digest(path):
    checksum = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def read_lines(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        return [line.rstrip("\r\n") for line in handle]


def atomic_text(path, text):
    with TemporaryDirectory(prefix="evaluation-write-", dir=RUNTIME) as temp:
        stage = Path(temp) / path.name
        stage.write_text(text, encoding="utf-8", newline="\n")
        stage.replace(path)


def detokenize(text, moses):
    tokens = []
    for token in text.split():
        if token in ATTACH_SPACY_SUFFIX and tokens and tokens[-1][-1:].isalpha():
            tokens[-1] += token
        else:
            tokens.append(token)
    return moses.detokenize(tokens, return_str=True, unescape=False)


def main():
    if Path(__file__).resolve().parent != RUNTIME or OUT.resolve() != OUT:
        raise RuntimeError("Start the evaluation runner in the project root.")
    sys.path.insert(0, str(PROJECT))
    sys.path.insert(0, str(RUNTIME / "vendor"))
    import spacy
    from sacremoses import MosesDetokenizer
    from data_pipeline import ParallelDataset, load_vocabularies
    from preprocess import tokenize

    start = perf_counter()
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    tokenized_path = OUT / "pred.tokenized.en.txt"
    output_paths = [OUT / name for name in ("pred.detok.en.txt", "ref.en.txt", "source.de.txt", "sacrebleu.json")]
    detok_path, ref_path, src_path, score_path = output_paths
    if config["state"] != "decoded" or any(path.exists() for path in output_paths):
        raise FileExistsError("The run has already been evaluated or contains published evaluation files.")
    expected_versions = {"spacy": "3.8.21", "sacremoses": "0.1.1", "joblib": "1.5.2", "sacrebleu": "2.6.0"}
    if any(version(pkg) != wanted for pkg, wanted in expected_versions.items()):
        raise ValueError("Evaluation software version mismatch.")

    moses = MosesDetokenizer(lang="en")
    assert detokenize("I ca n't go , and she 's here .", moses) == "I can't go, and she's here."
    assert detokenize("They are n’t ready .", moses) == "They aren’t ready."
    assert detokenize("They ’re here .", moses) == "They’re here."
    assert detokenize("A <unk> .", moses) == "A <unk>."
    assert detokenize("", moses) == ""

    metadata_path = PROCESSED / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata["settings"]["keep_case"] or metadata["tokenizers"]["de"]["name"] != "spacy.blank(de)" \
            or metadata["tokenizers"]["en"]["name"] != "spacy.blank(en)":
        raise ValueError("Expected the frozen lowercase spaCy preprocessing.")
    raw_de, raw_en = (RAW / f"{SPLIT}.{language}.gz" for language in ("de", "en"))
    for path in (raw_de, raw_en):
        if digest(path) != metadata["raw_files"][path.name]["sha256"]:
            raise ValueError(f"Raw file checksum mismatch: {path}")
    if digest(tokenized_path) != config["tokenized_sha256"]:
        raise ValueError("Tokenized predictions changed after decoding.")

    vocab_src, vocab_trg = load_vocabularies(PROCESSED)
    test = ParallelDataset(PROCESSED, SPLIT, vocab_src, vocab_trg)
    raw_sources, raw_refs, tokenized = map(read_lines, (raw_de, raw_en, tokenized_path))
    if len(test) != len(raw_sources) or len(test) != len(raw_refs) or len(test) != len(tokenized) or len(test) != 1000:
        raise ValueError("Test line counts disagree.")
    if test.line_numbers != list(range(1, len(test) + 1)):
        raise ValueError("Unexpected test line mapping.")
    tokenizer_de, tokenizer_en = spacy.blank("de").tokenizer, spacy.blank("en").tokenizer
    source_lines = []
    ref_lines = []
    for line, (source_ids, reference_ids) in zip(test.line_numbers, test):
        source, reference = raw_sources[line - 1], raw_refs[line - 1]
        if vocab_src.encode(tokenize(source.strip(), tokenizer_de, keep_case=False)) != source_ids:
            raise ValueError(f"German processed alignment mismatch at line {line}.")
        if vocab_trg.encode(tokenize(reference.strip(), tokenizer_en, keep_case=False)) != reference_ids:
            raise ValueError(f"English processed alignment mismatch at line {line}.")
        source_lines.append(source)
        ref_lines.append(reference)
    detok = [detokenize(line, moses) for line in tokenized]

    validation = {
        label: {"lines": len(lines), "empty": sum(not line.strip() for line in lines),
                "structural_tokens": sum(len(STRUCTURAL.findall(line)) for line in lines)}
        for label, lines in {"source": source_lines, "reference": ref_lines,
                             "prediction_tokenized": tokenized, "prediction_detokenized": detok}.items()
    }
    if validation["source"]["empty"] or validation["reference"]["empty"]:
        raise ValueError("Unexpected empty raw source/reference rows.")
    if validation["prediction_tokenized"]["empty"] != validation["prediction_detokenized"]["empty"]:
        raise ValueError("Detokenization changed which lines were empty.")
    if any(validation[key]["structural_tokens"] for key in ("prediction_tokenized", "prediction_detokenized")):
        raise ValueError("Structural specials remained in a prediction.")
    if sum(line.count("<unk>") for line in detok) != config["tokenized_diagnostics"]["unk_tokens"]:
        raise ValueError("Detokenization changed predicted unknown markers.")

    for path, lines in ((src_path, source_lines), (ref_path, ref_lines), (detok_path, detok)):
        atomic_text(path, "".join(line + "\n" for line in lines))
    post_seconds = perf_counter() - start

    relative = lambda path: path.relative_to(PROJECT).as_posix()
    command = [sys.executable, "-B", "-m", "sacrebleu", relative(ref_path), "-i", relative(detok_path),
               "-m", "bleu", "--lowercase", "--tokenize", "13a", "--smooth-method", "exp",
               "--format", "json", "--width", "6", "--encoding", "utf-8"]
    score_start = perf_counter()
    result = subprocess.run(command, cwd=PROJECT, encoding="utf-8", capture_output=True)
    duration = perf_counter() - score_start
    (RUNTIME / "sacrebleu.stdout.json").write_text(result.stdout, encoding="utf-8", newline="\n")
    (RUNTIME / "sacrebleu.stderr.log").write_text(result.stderr, encoding="utf-8", newline="\n")
    result.check_returncode()
    score = json.loads(result.stdout)
    if score.get("name") != "BLEU" or score.get("signature") != SIGNATURE:
        raise ValueError(f"Unexpected SacreBLEU signature: {score!r}")
    atomic_text(score_path, json.dumps(score, ensure_ascii=False, indent=2) + "\n")
    config["state"] = "evaluated"
    config["versions"].update(expected_versions)
    config["detokenization"] = {
        "language": "en",
        "rules": "MosesDetokenizer with unescape=False, after attaching spaCy n't/n’t and curly-apostrophe contraction suffixes to a preceding token ending in a letter.",
        "scope": "Predictions only. English references are the original raw lines.",
        "unknown_policy": "Keep model-generated <unk>; remove BOS, EOS and PAD before detokenization.",
    }
    config["alignment"] = {"raw_to_processed_src_and_trg_id_matches": len(test),
                           "raw_line_ids": "1 through 1000 in original order", "file_checks": validation}
    config["evaluation"] = {
        "bleu4": score["score"], "signature": score["signature"], "references": 1, "lowercase": True,
        "tokenizer": "13a", "smooth_method": "exp", "effective_order": False,
        "command": command, "cwd": str(PROJECT), "score_file": relative(score_path),
    }
    config["timings_seconds"].update({"detok_alignment_publish": post_seconds, "sacrebleu": duration,
                                      "postprocess_wall": perf_counter() - start})
    config["sha256_files"] = {
        relative(path): digest(path)
        for path in (raw_de, raw_en, PROCESSED / f"{SPLIT}.jsonl", PROCESSED / "vocab.json",
                     metadata_path, tokenized_path, detok_path, ref_path, src_path, score_path)
    }
    atomic_text(CONFIG_PATH, json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"score": score, "line_checks": validation, "timing": config["timings_seconds"]},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
