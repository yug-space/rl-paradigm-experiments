"""Exact reverse KL against a frozen teacher over the legal rollout actions."""

from algorithms._distillation import reverse_kl, score_teacher, student_rollout


def loss(experiment, batch, teacher):
    prompts, first_tokens, _ = student_rollout(experiment, batch)
    target = score_teacher(experiment, teacher, prompts, first_tokens, constrained=True)
    student = experiment.score(prompts, first_tokens, constrained=True)
    return reverse_kl(student.log_softmax(-1), target.log_softmax(-1))
