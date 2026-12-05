"""Token divergences on fixed student-sampled prefixes."""

from torch.nn import functional as F


def reverse_kl(student_logits, teacher_logits):
    student = F.log_softmax(student_logits.float(), dim=-1)
    teacher = F.log_softmax(teacher_logits.detach().float(), dim=-1)
    return (student.exp() * (student - teacher)).sum(dim=-1).mean()
