"""Translate a sentence using a saved model and its tokenizer."""

import argparse
from pathlib import Path

import torch

from .data import decode_translation, encode_source
from .model import resolve_device
from .runtime import load_translator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()
    if not args.text.strip() or args.max_new_tokens < 1:
        parser.error("Provide nonempty text and a positive generation limit.")

    device = resolve_device(args.device)
    try:
        model, tokenizer = load_translator(args.checkpoint, device)
    except ValueError as error:
        parser.error(str(error))
    source = torch.tensor([encode_source(tokenizer, args.text)], device=device)
    with torch.inference_mode():
        tokens, _ = model.generate(source, args.max_new_tokens)
    print(decode_translation(tokenizer, tokens[0].tolist()))


if __name__ == "__main__":
    main()
