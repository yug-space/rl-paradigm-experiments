"""Group relative policy optimization with token-wise clipped ratios."""

import torch


def group_advantage(rewards):
    return (rewards - rewards.mean(1, keepdim=True)) / (rewards.std(1, keepdim=True) + 1e-4)


def clipped_objective(logps, old_logps, advantage):
    ratio = (logps - old_logps).exp()
    return torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)


def train(experiment, rows):
    optimizer = torch.optim.AdamW(experiment.parameters.values(), lr=experiment.args.lr)
    for step in range(0, experiment.args.steps, 2):
        batch = experiment.rng.choices(rows, k=experiment.args.batch_size)
        prompts, traces, rewards = experiment.reward_batch(batch)
        advantage = group_advantage(rewards).flatten().to(experiment.device)[:, None]
        with torch.no_grad():
            old_logps = experiment.action_logprobs(prompts, traces)
        # Two updates per group unless only one update remains. Reference KL is zero.
        for _ in range(min(2, experiment.args.steps - step)):
            logps = experiment.action_logprobs(prompts, traces)
            objective = clipped_objective(logps, old_logps, advantage)
            experiment.step(optimizer, -objective.mean())
