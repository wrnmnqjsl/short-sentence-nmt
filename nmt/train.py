"""Train a translation model and select a checkpoint by validation chrF."""

import argparse
from base64 import b64encode
from itertools import zip_longest
import json
from pathlib import Path
import random
import time

import sentencepiece as spm
from sacrebleu.metrics import CHRF
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from .data import BOS_ID, EOS_ID, PAD_ID, decode_translation, encode_source, read_split
from .model import resolve_device
from .runtime import MODEL_IMPLEMENTATIONS, build_model


def training_batch(examples: list[tuple[Tensor, Tensor]]) -> tuple[Tensor, Tensor]:
    sources, targets = zip(*examples)
    return (
        pad_sequence(sources, batch_first=True, padding_value=PAD_ID),
        pad_sequence(targets, batch_first=True, padding_value=PAD_ID),
    )


def train_epoch(model, loader, optimizer, device: torch.device) -> float:
    model.train()
    total_loss = 0.0
    total_tokens = 0
    for source, target in loader:
        labels = target[:, 1:]
        tokens = labels.ne(PAD_ID).sum().item()
        optimizer.zero_grad(set_to_none=True)
        logits = model(source.to(device), target[:, :-1].to(device))
        token_loss = F.cross_entropy(
            logits.flatten(0, 1), labels.to(device).reshape(-1),
            ignore_index=PAD_ID, reduction="sum",
        )
        (token_loss / tokens).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += token_loss.item()
        total_tokens += tokens
    return total_loss / total_tokens


@torch.inference_mode()
def validation_score(
    model: nn.Module, sources: list[Tensor], references: list[list[str | None]],
    tokenizer: spm.SentencePieceProcessor, metric: CHRF, batch_size: int,
    max_new_tokens: int, device: torch.device,
) -> float:
    model.eval()
    predictions = []
    for offset in range(0, len(sources), batch_size):
        batch = pad_sequence(
            sources[offset:offset + batch_size], batch_first=True, padding_value=PAD_ID
        )
        tokens, _ = model.generate(batch.to(device), max_new_tokens)
        predictions.extend(decode_translation(tokenizer, row) for row in tokens.tolist())
    return metric.corpus_score(predictions, references).score


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = resolve_device(args.device)
    tokenizer_bytes = (args.data_dir / "tokenizer.model").read_bytes()
    tokenizer = spm.SentencePieceProcessor(model_proto=tokenizer_bytes)
    checkpoint_tokenizer = b64encode(tokenizer_bytes).decode("ascii")
    model_config = {**args.model_config, "vocab_size": tokenizer.vocab_size()}
    model = build_model(args.model, model_config).to(device)
    training = read_split(args.data_dir / "train.jsonl")[:args.train_limit]
    validation = read_split(args.data_dir / "valid.jsonl")[:args.valid_limit]
    if not training or not validation:
        raise ValueError("Training and validation sets must both contain examples.")

    pairs = []
    for example in training:
        source = torch.tensor(encode_source(tokenizer, example["source"]))
        for reference in example["references"]:
            target = [BOS_ID] + tokenizer.encode(reference["text"]) + [EOS_ID]
            pairs.append((source, torch.tensor(target)))
    validation_sources = [
        torch.tensor(encode_source(tokenizer, example["source"])) for example in validation
    ]
    reference_rows = [[ref["text"] for ref in example["references"]] for example in validation]
    references = [list(stream) for stream in zip_longest(*reference_rows)]
    loader = DataLoader(
        pairs, batch_size=args.batch_size, shuffle=True, collate_fn=training_batch,
        generator=torch.Generator().manual_seed(args.seed),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    metric = CHRF()
    args.run_dir.mkdir(parents=True, exist_ok=False)
    settings = {
        **vars(args),
        "data_dir": str(args.data_dir),
        "run_dir": str(args.run_dir),
        "model_config": model_config,
        "parameters": sum(p.numel() for p in model.parameters()),
        "resolved_device": str(device),
        "torch_version": str(torch.__version__),
        "data_manifest": json.loads((args.data_dir / "manifest.json").read_text(encoding="utf-8")),
    }
    (args.run_dir / "config.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print(
        f"Model {args.model} | device {device} | {len(pairs)} training pairs | "
        f"{len(validation)} validation sources",
        flush=True,
    )

    best_score = float("-inf")
    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        loss = train_epoch(model, loader, optimizer, device)
        score = validation_score(
            model, validation_sources, references, tokenizer, metric,
            args.batch_size, args.max_new_tokens, device,
        )
        metrics = {
            "epoch": epoch,
            "train_loss": loss,
            "valid_chrf": score,
            "chrf_signature": str(metric.get_signature()),
            "seconds": round(time.perf_counter() - started, 2),
        }
        if score > best_score:
            best_score = score
            pending = args.run_dir / "best.tmp"
            torch.save(
                {
                    "model": args.model,
                    "model_config": model_config,
                    "model_state": model.state_dict(),
                    "tokenizer": checkpoint_tokenizer,
                    "epoch": epoch,
                    "valid_chrf": score,
                },
                pending,
            )
            pending.replace(args.run_dir / "best.pt")
        with (args.run_dir / "metrics.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(metrics) + "\n")
        print(f"Epoch {epoch:02d} | loss {loss:.4f} | valid chrF {score:.2f} "
              f"| {metrics['seconds']:.1f}s", flush=True)

    print(f"Best validation chrF {best_score:.2f} | {args.run_dir / 'best.pt'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--model", choices=MODEL_IMPLEMENTATIONS, default="lstm")
    parser.add_argument(
        "--model-config", type=json.loads, default={}, metavar="JSON",
        help="Optional JSON object of model constructor arguments",
    )
    parser.add_argument("--run-dir", type=Path, help="Defaults to runs/<model>")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--train-limit", type=int, help="Limit training source groups for a smoke run")
    parser.add_argument("--valid-limit", type=int, help="Limit validation source groups for a smoke run")
    args = parser.parse_args()
    counts = [args.epochs, args.batch_size, args.max_new_tokens]
    counts += [limit for limit in (args.train_limit, args.valid_limit) if limit is not None]
    if min(counts) < 1 or not args.learning_rate > 0:
        parser.error("Training counts and learning rate must be positive.")
    if not isinstance(args.model_config, dict) or "vocab_size" in args.model_config:
        parser.error("--model-config must be an object. The tokenizer sets vocab_size.")
    args.run_dir = args.run_dir or Path("runs") / args.model
    try:
        train(args)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
