"""Two domains of two-token modular arithmetic with disjoint prompt splits."""

from itertools import product

import torch

MOD = 11
ADD, MUL, ANSWER, REFERENCE, FEEDBACK, NONE, FIRST, SECOND, PASS = range(MOD, MOD + 9)
VOCAB = MOD + 9
DOMAINS = ("add", "multiply")


def dataset(device):
    rows = torch.tensor(list(product((ADD, MUL), range(MOD), range(MOD), range(MOD))),
                        device=device)
    op, a, b, c = rows.unbind(dim=1)
    intermediate = torch.where(op == ADD, a + b, a * b) % MOD
    target = torch.stack((intermediate, (intermediate + c) % MOD), dim=1)
    # Keep swapped operand pairs together, since both operations commute.
    lo, hi = torch.minimum(a, b), torch.maximum(a, b)
    held_out = (lo + 3 * hi + 7 * c) % 5 == 0
    return rows[~held_out], target[~held_out], rows[held_out], target[held_out]


def draw(rows, targets, size, rng):
    indices = torch.randint(len(rows), (size,), generator=rng, device=rows.device)
    return rows[indices], targets[indices]


def column(rows, token):
    return torch.full_like(rows[:, :1], token)


def prompt(rows):
    return torch.cat((rows, column(rows, ANSWER)), dim=1)


def reference_prompt(rows, targets):
    return torch.cat((rows, column(rows, REFERENCE), targets, column(rows, ANSWER)), dim=1)


def feedback_prompt(rows, targets, attempt):
    wrong = attempt != targets
    position = torch.where(wrong[:, 0], FIRST, torch.where(wrong[:, 1], SECOND, PASS))
    expected = torch.where(wrong[:, 0], targets[:, 0], torch.where(wrong[:, 1], targets[:, 1], NONE))
    return torch.cat((rows, column(rows, FEEDBACK), position[:, None], expected[:, None],
                      column(rows, ANSWER)), dim=1)
