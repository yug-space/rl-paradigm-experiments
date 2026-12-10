"""Sampled on-policy distillation over the legal rollout actions."""

from algorithms._distillation import score_teacher, student_rollout, token_mean


def sampled_reverse_kl_loss(student_logp, teacher_logp, actions, mask=None):
    """Use the detached teacher-minus-student log ratio as the token advantage."""
    indices = actions.unsqueeze(-1)
    student_selected = student_logp.gather(-1, indices).squeeze(-1)
    teacher_selected = teacher_logp.gather(-1, indices).squeeze(-1)
    advantage = (teacher_selected - student_selected).detach()
    return token_mean(-(advantage * student_selected), mask)


def loss(experiment, batch, teacher):
    prompts, first_tokens, actions = student_rollout(experiment, batch)
    target = score_teacher(experiment, teacher, prompts, first_tokens, constrained=True)
    student = experiment.score(prompts, first_tokens, constrained=True)
    return sampled_reverse_kl_loss(
        student.log_softmax(-1), target.log_softmax(-1), actions.to(experiment.device)
    )
