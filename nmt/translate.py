"""Translate a sentence using a saved LSTM checkpoint and its tokenizer."""

import argparse
from base64 import b64decode
from pathlib import Path

import sentencepiece as spm
import torch

from .data import decode_translation, encode_source
from .model import LSTMTranslator, resolve_device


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
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    tokenizer_bytes = checkpoint["tokenizer"]
    if isinstance(tokenizer_bytes, str):
        tokenizer_bytes = b64decode(tokenizer_bytes, validate=True)
    tokenizer = spm.SentencePieceProcessor(model_proto=tokenizer_bytes)
    model = LSTMTranslator(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    source = torch.tensor([encode_source(tokenizer, args.text)], device=device)
    tokens, _ = model.generate(source, args.max_new_tokens)
    print(decode_translation(tokenizer, tokens[0].tolist()))


if __name__ == "__main__":
    main()
