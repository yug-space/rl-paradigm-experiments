"""Multi-teacher on-policy distillation with domain-routed specialists."""

import torch

from algorithms import rloo
from algorithms._distillation import reverse_kl, student_rollout
from smollm2 import restore, snapshot


def train_experts(experiment, rows, warm):
    experts = {}
    for domain in ("add", "multiply"):
        restore(experiment.parameters, warm)
        subset = [row for row in rows if row.domain == domain]
        experiment.fit(
            subset,
            experiment.args.expert_steps,
            lambda batch, _: rloo.loss(experiment, batch),
            f"MOPD {domain} teacher",
        )
        experts[domain] = snapshot(experiment.parameters)
    return experts


@torch.no_grad()
def routed_scores(experiment, batch, prompts, first_tokens, experts):
    current = snapshot(experiment.parameters)
    scores = torch.empty(
        len(batch), 2, experiment.model.embed_tokens.num_embeddings,
        device=experiment.device,
    )
    try:
        for domain, weights in experts.items():
            indices = [i for i, row in enumerate(batch) if row.domain == domain]
            if indices:
                restore(experiment.parameters, weights)
                logits = experiment.score(
                    [prompts[i] for i in indices], [first_tokens[i] for i in indices]
                )
                scores[torch.tensor(indices, device=experiment.device)] = logits
        return scores
    finally:
        restore(experiment.parameters, current)


def loss(experiment, batch, experts):
    prompts, first_tokens, _ = student_rollout(experiment, batch)
    target = routed_scores(experiment, batch, prompts, first_tokens, experts)
    student = experiment.score(prompts, first_tokens)
    return reverse_kl(student.log_softmax(-1), target.log_softmax(-1))
