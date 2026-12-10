"""REINFORCE with a leave-one-out baseline across responses to each prompt."""

from algorithms.reinforce import trajectory_loss


def leave_one_out_advantage(rewards):
    others = (rewards.sum(dim=1, keepdim=True) - rewards) / (rewards.shape[1] - 1)
    return rewards - others


def loss(experiment, batch):
    prompts, traces, rewards = experiment.reward_batch(batch)
    logps = experiment.action_logprobs(prompts, traces)
    return trajectory_loss(logps, leave_one_out_advantage(rewards))
