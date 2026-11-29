"""Prepare the ManyThings/Tatoeba English–Mandarin corpus."""

import argparse
from collections.abc import Iterator
from hashlib import sha256
import io
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from typing import TypedDict
import unicodedata
from zipfile import ZipFile

from opencc import OpenCC
import sentencepiece as spm


PAD_ID, BOS_ID, EOS_ID, UNK_ID = 0, 1, 2, 3
SOURCE_URL = "https://www.manythings.org/anki/cmn-eng.zip"


class Reference(TypedDict):
    text: str
    attribution: list[str]


class Example(TypedDict):
    source: str
    references: list[Reference]


def normalize_english(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def read_corpus(zip_bytes: bytes) -> list[Example]:
    converter = OpenCC("t2s")
    sources: dict[str, str] = {}
    translations: dict[str, dict[str, list[str]]] = {}
    with ZipFile(io.BytesIO(zip_bytes)) as archive, archive.open("cmn.txt") as file:
        for line_number, line in enumerate(io.TextIOWrapper(file, "utf-8-sig"), 1):
            if not line.strip():
                continue
            columns = line.rstrip("\r\n").split("\t", 2)
            if len(columns) != 3 or not columns[2].strip():
                raise ValueError(f"Expected English, Chinese and attribution on line {line_number}")
            english, chinese, attribution = columns
            english = normalize_english(english)
            chinese = converter.convert(" ".join(unicodedata.normalize("NFC", chinese).split()))
            if not english or not chinese:
                continue
            key = english.casefold()
            sources.setdefault(key, english)
            credits = translations.setdefault(key, {}).setdefault(chinese, [])
            if attribution.strip() not in credits:
                credits.append(attribution.strip())

    return [
        {
            "source": sources[key],
            "references": [
                {"text": text, "attribution": credits}
                for text, credits in translations[key].items()
            ],
        }
        for key in sorted(sources)
    ]


def training_text(examples: list[Example]) -> Iterator[str]:
    for example in examples:
        yield example["source"]
        for reference in example["references"]:
            yield reference["text"]


def prepare(zip_path: Path, output: Path, seed: int, vocab_size: int) -> dict:
    if output.exists():
        raise FileExistsError(f"{output} already exists. Choose a new output directory.")
    zip_bytes = zip_path.read_bytes()
    examples = read_corpus(zip_bytes)
    held_out = len(examples) // 10
    if held_out == 0:
        raise ValueError("Need at least 10 distinct English sentences for the three splits.")
    random.Random(seed).shuffle(examples)
    train_end = len(examples) - 2 * held_out
    valid_end = len(examples) - held_out
    splits = {
        "train": examples[:train_end],
        "valid": examples[train_end:valid_end],
        "test": examples[valid_end:],
    }

    tokenizer = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=training_text(splits["train"]),
        model_writer=tokenizer,
        model_type="bpe",
        vocab_size=vocab_size,
        character_coverage=0.9995,
        shuffle_input_sentence=False,
        num_threads=1,
        pad_id=PAD_ID,
        bos_id=BOS_ID,
        eos_id=EOS_ID,
        unk_id=UNK_ID,
        minloglevel=2,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "prepared"
        staging.mkdir()
        model_bytes = tokenizer.getvalue()
        (staging / "tokenizer.model").write_bytes(model_bytes)
        manifest = {
            "source_url": SOURCE_URL,
            "archive_sha256": sha256(zip_bytes).hexdigest(),
            "split_seed": seed,
            "vocab_size": vocab_size,
            "tokenizer_sha256": sha256(model_bytes).hexdigest(),
            "splits": {},
        }
        for name, split in splits.items():
            path = staging / f"{name}.jsonl"
            with path.open("w", encoding="utf-8", newline="\n") as file:
                for example in split:
                    file.write(json.dumps(example, ensure_ascii=False) + "\n")
            manifest["splits"][name] = {
                "sources": len(split),
                "pairs": sum(len(example["references"]) for example in split),
                "sha256": sha256(path.read_bytes()).hexdigest(),
            }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        staging.rename(output)
    return manifest


def read_split(path: Path) -> list[Example]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def encode_source(tokenizer: spm.SentencePieceProcessor, text: str) -> list[int]:
    return tokenizer.encode(normalize_english(text)) + [EOS_ID]


def decode_translation(tokenizer: spm.SentencePieceProcessor, ids: list[int]) -> str:
    if EOS_ID in ids:
        ids = ids[:ids.index(EOS_ID)]
    return tokenizer.decode(ids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, required=True, help="Downloaded cmn-eng.zip")
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vocab-size", type=int, default=4000)
    args = parser.parse_args()
    manifest = prepare(args.zip, args.output, args.seed, args.vocab_size)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
