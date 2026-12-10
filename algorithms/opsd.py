"""On-policy self-distillation with a worked reference in the teacher context."""

import math

import torch

from algorithms._distillation import student_rollout, token_mean


def jensen_shannon(student_logp, teacher_logp, mask=None):
    mixture = student_logp.logaddexp(teacher_logp) - math.log(2)
    divergence = (
        student_logp.exp() * (student_logp - mixture)
        + teacher_logp.exp() * (teacher_logp - mixture)
    ) * 0.5
    return token_mean(divergence.sum(-1), mask)


def loss(experiment, batch):
    prompts, first_tokens, _ = student_rollout(experiment, batch)
    with torch.no_grad():
        target = experiment.score([row.reference for row in batch], first_tokens)
    student = experiment.score(prompts, first_tokens)
    return jensen_shannon(student.log_softmax(-1), target.log_softmax(-1))
