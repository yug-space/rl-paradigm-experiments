"""Shared rollout, teacher scoring, and reductions for distillation."""

import torch

from smollm2 import restore, snapshot


def student_rollout(experiment, batch):
    prompts = [row.prompt for row in batch]
    actions = experiment.rollout(prompts, sample=True)
    first_tokens = experiment.symbol_lookup[actions[:, 0]].tolist()
    return prompts, first_tokens, actions


@torch.no_grad()
def score_teacher(experiment, weights, prompts, first_tokens, *, constrained=False):
    current = snapshot(experiment.parameters)
    try:
        restore(experiment.parameters, weights)
        return experiment.score(prompts, first_tokens, constrained=constrained)
    finally:
        restore(experiment.parameters, current)


def token_mean(losses, mask):
    if mask is not None:
        losses = losses[mask]
    return losses.mean()


def reverse_kl(student_logp, teacher_logp, mask=None):
    divergence = student_logp.exp() * (student_logp - teacher_logp)
    return token_mean(divergence.sum(-1), mask)
