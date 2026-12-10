"""Supervised fine-tuning with teacher-forced target traces."""

import torch
from torch.nn import functional as F


def cross_entropy(experiment, prompts, targets):
    first = experiment.symbol_lookup[targets[:, 0]].tolist()
    logits = experiment.score(prompts, first)
    tokens = experiment.symbols[targets.to(experiment.device)]
    return F.cross_entropy(logits.flatten(0, 1), tokens.flatten())


def loss(experiment, batch):
    return cross_entropy(
        experiment, [row.prompt for row in batch], torch.tensor([row.target for row in batch])
    )
