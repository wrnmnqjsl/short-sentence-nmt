"""Sequence-to-sequence LSTM with a fixed encoder summary."""

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence

from .data import BOS_ID, EOS_ID, PAD_ID


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


class LSTMTranslator(nn.Module):
    def __init__(
        self, vocab_size: int, embedding_size: int = 128,
        hidden_size: int = 192, dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.source_embedding = nn.Embedding(vocab_size, embedding_size, padding_idx=PAD_ID)
        self.target_embedding = nn.Embedding(vocab_size, embedding_size, padding_idx=PAD_ID)
        self.embedding_dropout = nn.Dropout(dropout)
        self.encoder = nn.LSTM(embedding_size, hidden_size, batch_first=True)
        self.decoder = nn.LSTM(embedding_size + hidden_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, vocab_size)

    def encode(self, src_ids: Tensor) -> tuple[Tensor, Tensor]:
        lengths = src_ids.ne(PAD_ID).sum(dim=1).cpu()
        embeddings = self.embedding_dropout(self.source_embedding(src_ids))
        packed = pack_padded_sequence(
            embeddings, lengths, batch_first=True, enforce_sorted=False
        )
        _, state = self.encoder(packed)
        return state

    def decode(
        self, tgt_ids: Tensor, summary: Tensor, state: tuple[Tensor, Tensor],
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        embeddings = self.embedding_dropout(self.target_embedding(tgt_ids))
        context = summary.unsqueeze(1).expand(-1, tgt_ids.size(1), -1)
        hidden, state = self.decoder(torch.cat((embeddings, context), dim=-1), state)
        return self.output(hidden), state

    def forward(self, src_ids: Tensor, tgt_input_ids: Tensor) -> Tensor:
        state = self.encode(src_ids)
        summary = state[0][-1]
        logits, _ = self.decode(tgt_input_ids, summary, state)
        return logits

    @torch.inference_mode()
    def generate(self, src_ids: Tensor, max_new_tokens: int = 64) -> tuple[Tensor, None]:
        state = self.encode(src_ids)
        summary = state[0][-1]
        previous = src_ids.new_full((src_ids.size(0), 1), BOS_ID)
        finished = torch.zeros_like(previous, dtype=torch.bool)
        generated = []
        for _ in range(max_new_tokens):
            logits, state = self.decode(previous, summary, state)
            logits[..., [PAD_ID, BOS_ID]] = -torch.inf
            next_token = logits.argmax(dim=-1).masked_fill(finished, PAD_ID)
            generated.append(next_token)
            finished |= next_token.eq(EOS_ID)
            if finished.all():
                break
            previous = next_token
        return torch.cat(generated, dim=1), None
