"""Self-distillation policy optimization with verifier feedback and an EMA teacher."""

import torch

from algorithms._distillation import reverse_kl, score_teacher, student_rollout


def loss(experiment, batch, ema):
    prompts, first_tokens, actions = student_rollout(experiment, batch)
    feedback = []
    for row, (first, second) in zip(batch, actions.tolist(), strict=True):
        if first != row.target[0]:
            feedback.append(row.feedback[0])
        elif second != row.target[1]:
            feedback.append(row.feedback[1])
        else:
            feedback.append(row.feedback[2])
    target = score_teacher(experiment, ema, feedback, first_tokens)
    student = experiment.score(prompts, first_tokens)
    return reverse_kl(student.log_softmax(-1), target.log_softmax(-1))


@torch.no_grad()
def update_teacher(ema, parameters):
    for name, param in parameters.items():
        ema[name].lerp_(param, 0.01)
