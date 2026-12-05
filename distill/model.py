"""A tiny decoder-only language model with a fixed two-token generation horizon."""

import torch
from torch import nn

from .task import VOCAB


class Decoder(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        self.token = nn.Embedding(VOCAB, width)
        self.position = nn.Embedding(12, width)
        self.blocks = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width, 4, width * 2, dropout=0,
                                       batch_first=True, norm_first=True),
            num_layers=2,
            enable_nested_tensor=False,
        )
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, VOCAB))

    def forward(self, tokens):
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        hidden = self.token(tokens) + self.position(positions)
        causal = positions[None, :] > positions[:, None]
        return self.head(self.blocks(hidden, mask=causal))


def score(model, prefix, completion):
    """Index t predicts completion[t], after seeing only completion[:t]."""
    inputs = torch.cat((prefix, completion[:, :-1]), dim=1)
    return model(inputs)[:, prefix.shape[1] - 1:, :]


@torch.no_grad()
def rollout(model, prefix, rng=None):
    tokens = prefix
    for _ in range(2):
        logits = model(tokens)[:, -1]
        next_token = (logits.argmax(dim=-1, keepdim=True) if rng is None else
                      torch.multinomial(logits.softmax(-1), 1, generator=rng))
        tokens = torch.cat((tokens, next_token), dim=1)
    return tokens[:, prefix.shape[1]:]
