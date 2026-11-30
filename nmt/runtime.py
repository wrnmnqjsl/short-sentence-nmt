"""Shared model construction and checkpoint loading."""

from base64 import b64decode
from importlib import import_module
from pathlib import Path

import sentencepiece as spm
import torch
from torch import nn


MODEL_IMPLEMENTATIONS = {
    "lstm": ("model", "LSTMTranslator"),
    "lstm_attention": ("lstm_attention", "LSTMAttentionTranslator"),
    "transformer": ("transformer", "TransformerTranslator"),
}


def build_model(name: str, config: dict) -> nn.Module:
    if name not in MODEL_IMPLEMENTATIONS:
        raise ValueError(f"Unknown model {name!r}. Choose from {', '.join(MODEL_IMPLEMENTATIONS)}.")
    module, class_name = MODEL_IMPLEMENTATIONS[name]
    module_path = f"{__package__}.{module}"
    try:
        implementation = import_module(module_path)
    except ModuleNotFoundError as error:
        if error.name != module_path:
            raise
        raise ValueError(f"Model {name!r} requires nmt/{module}.py with class {class_name}.") from error

    constructor = getattr(implementation, class_name, None)
    if constructor is None:
        raise ValueError(f"Model {name!r} requires class {class_name} in {module_path}.")
    try:
        model = constructor(**config)
    except TypeError as error:
        raise ValueError(f"Invalid configuration for model {name!r}: {error}") from error
    if not isinstance(model, nn.Module) or not callable(getattr(model, "generate", None)):
        raise ValueError(f"{class_name} must be an nn.Module with a generate method.")
    return model


def load_translator(
    checkpoint_path: Path, device: torch.device,
) -> tuple[nn.Module, spm.SentencePieceProcessor]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = build_model(checkpoint["model"], checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state"])

    tokenizer_bytes = checkpoint["tokenizer"]
    if isinstance(tokenizer_bytes, str):
        tokenizer_bytes = b64decode(tokenizer_bytes, validate=True)
    tokenizer = spm.SentencePieceProcessor(model_proto=tokenizer_bytes)
    return model.to(device).eval(), tokenizer
