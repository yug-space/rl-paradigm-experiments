"""REINFORCE with the verified reward as the trajectory weight."""


def trajectory_loss(logps, advantages):
    return -(logps.sum(dim=1) * advantages.flatten().to(logps.device)).mean()


def loss(experiment, batch):
    prompts, traces, rewards = experiment.reward_batch(batch)
    logps = experiment.action_logprobs(prompts, traces)
    return trajectory_loss(logps, rewards)
