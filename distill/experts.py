"""Specialist reinforcement learning and domain-routed teacher scoring."""

import copy

import torch

from .model import rollout, score
from .objectives import reverse_kl
from .task import ADD, MUL, draw, prompt


def train_experts(base, rows, targets, steps, size, rng, update):
    experts = {}
    for op in (ADD, MUL):
        expert = copy.deepcopy(base)
        optimizer = torch.optim.AdamW(expert.parameters(), lr=0.001)
        belongs = rows[:, 0] == op
        domain = rows[belongs], targets[belongs]
        group_size = 8
        for _ in range(steps):
            batch, answers = draw(*domain, size, rng)
            prefix = prompt(batch).repeat_interleave(group_size, dim=0)
            completion = rollout(expert, prefix, rng)
            correct = completion == answers.repeat_interleave(group_size, dim=0)
            # Exact trace gives 1. Partial credit gives 0.25 per correct token.
            reward = (0.5 * correct.all(dim=1) + 0.25 * correct.sum(dim=1)).reshape(size, group_size)
            others_mean = (reward.sum(dim=1, keepdim=True) - reward) / (group_size - 1)
            advantage = (reward - others_mean).flatten()
            logp = score(expert, prefix, completion).log_softmax(-1)
            sampled = logp.gather(-1, completion.unsqueeze(-1)).squeeze(-1).sum(dim=1)
            update(expert, optimizer, -(advantage * sampled).mean())
        experts[op] = expert.requires_grad_(False).eval()
    return experts


def routed_loss(model, experts, rows, prefix, completion):
    student = score(model, prefix, completion)
    teacher = torch.empty_like(student)
    with torch.no_grad():
        for op, expert in experts.items():
            belongs = rows[:, 0] == op
            if belongs.any():
                teacher[belongs] = score(expert, prefix[belongs], completion[belongs])
    return reverse_kl(student, teacher)
