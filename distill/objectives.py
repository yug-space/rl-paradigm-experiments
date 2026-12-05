"""Token divergences on fixed student-sampled prefixes."""

from math import log

from torch.nn import functional as F


LOG_TWO = log(2)


def reverse_kl(student_logits, teacher_logits):
    student = F.log_softmax(student_logits.float(), dim=-1)
    teacher = F.log_softmax(teacher_logits.detach().float(), dim=-1)
    return (student.exp() * (student - teacher)).sum(dim=-1).mean()


def js_divergence(student_logits, teacher_logits):
    student = F.log_softmax(student_logits.float(), dim=-1)
    teacher = F.log_softmax(teacher_logits.detach().float(), dim=-1)
    mixture = student.logaddexp(teacher) - LOG_TWO
    return (0.5 * (student.exp() * (student - mixture) +
                   teacher.exp() * (teacher - mixture))).sum(dim=-1).mean()
