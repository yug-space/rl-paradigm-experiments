"""Arithmetic traces and student training objectives."""

from dataclasses import dataclass
from itertools import product
import math
import random
import time

import torch
from torch import nn
from torch.nn import functional as F

from smollm2 import restore, snapshot


ACTION_OPD = ("opd_action_kl", "opd_policy_gradient")
EXTERNAL_TEACHER = ("opd", *ACTION_OPD)
SYMBOLS = "0123456789A"  # A encodes residue 10 as one token.


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


@dataclass(frozen=True)
class Example:
    domain: str
    prompt: list[int]
    reference: list[int]
    feedback: tuple[list[int], list[int], list[int]]
    target: tuple[int, int]


def make_data(tokenizer):
    train, held_out = [], []
    for domain, a, b, c in product(("add", "multiply"), range(11), range(11), range(11)):
        middle = (a + b if domain == "add" else a * b) % 11
        final = (middle + c) % 11
        op = "+" if domain == "add" else "*"
        question = f"Mod 11: ({a}{op}{b})+{c}\n"
        trace = SYMBOLS[middle] + SYMBOLS[final]
        prompts = [
            question + "Trace:",
            question + f"Reference: {trace}\nTrace:",
            question + f"First digit should be {trace[0]}.\nTrace:",
            question + f"Second digit should be {trace[1]}.\nTrace:",
            question + "Both digits correct.\nTrace:",
        ]
        plain, reference, first, second, passed = [
            item.ids for item in tokenizer.encode_batch(prompts, add_special_tokens=False)
        ]
        example = Example(domain, plain, reference, (first, second, passed), (middle, final))
        split = held_out if (min(a, b) + 3 * max(a, b) + 7 * c) % 5 == 0 else train
        split.append(example)
    return train, held_out


def sampled_reverse_kl_loss(student_logp, teacher_logp, actions):
    """Token-local policy gradient with the stopped teacher/student log-ratio as advantage."""
    selected = actions.unsqueeze(-1)
    logp = student_logp.gather(-1, selected)
    logq = teacher_logp.gather(-1, selected)
    advantage = (logq - logp).detach()
    return -(advantage * logp).mean()


class Experiment:
    def __init__(self, model, parameters, tokenizer, args, device):
        self.model = model
        self.parameters = parameters
        self.args = args
        self.device = device
        self.sampled_tokens = 0
        codes = [item.ids for item in tokenizer.encode_batch(list(SYMBOLS), add_special_tokens=False)]
        if any(len(code) != 1 for code in codes) or len(set(sum(codes, []))) != len(SYMBOLS):
            raise ValueError("Each arithmetic symbol must have its own single token")
        self.symbol_ids = [code[0] for code in codes]
        self.symbols = torch.tensor(self.symbol_ids, device=device)
        self.symbol_lookup = torch.tensor(self.symbol_ids)
        self.rng = random.Random(args.seed)
        # A CPU generator also lets Apple MPS runs use a seeded sampler.
        self.sampler = torch.Generator().manual_seed(args.seed + 1)

    def score(self, prompts, first=None, constrained=False):
        width = max(map(len, prompts)) + (first is not None)
        token_rows, positions = [], []
        for i, prompt in enumerate(prompts):
            row = prompt if first is None else prompt + [first[i]]
            token_rows.append(row + [0] * (width - len(row)))
            positions.append([len(prompt) - 1] if first is None else [len(prompt) - 1, len(prompt)])
        tokens = torch.tensor(token_rows, device=self.device)
        readout = torch.tensor(positions, device=self.device)
        # Right padding lies beyond every scored prefix, so the causal mask suffices.
        vocab = self.symbols if constrained else None
        return self.model(tokens, readout, vocab)

    @torch.no_grad()
    def rollout(self, prompts, sample):
        if sample:
            self.sampled_tokens += 2 * len(prompts)

        def pick(logits):
            if not sample:
                return logits.argmax(dim=-1).cpu()
            return torch.multinomial(logits.cpu().softmax(-1), 1, generator=self.sampler).squeeze(-1)

        def next_scores(first=None):
            if self.args.rollout_head == "dense":
                return self.score(prompts, first).index_select(-1, self.symbols)
            return self.score(prompts, first, constrained=True)

        first = pick(next_scores()[:, 0])
        first_tokens = self.symbol_lookup[first].tolist()
        second = pick(next_scores(first_tokens)[:, 1])
        return torch.stack((first, second), dim=1)

    def supervised(self, prompts, targets):
        first = self.symbol_lookup[targets[:, 0]].tolist()
        logits = self.score(prompts, first)
        return F.cross_entropy(logits.flatten(0, 1), self.symbols[targets.to(self.device)].flatten())

    def step(self, optimizer, loss):
        if not torch.isfinite(loss.detach()).item():
            raise FloatingPointError(f"Nonfinite loss: {loss.detach().item()}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.parameters.values(), 1.0)
        optimizer.step()
        return loss.detach().item()

    def fit(self, rows, steps, objective, label):
        optimizer = torch.optim.AdamW(self.parameters.values(), lr=self.args.lr)
        started = time.perf_counter()
        report_every = max(1, steps // 4)
        for step in range(1, steps + 1):
            batch = self.rng.choices(rows, k=self.args.batch_size)
            loss = self.step(optimizer, objective(batch, step))
            if step == 1 or step % report_every == 0 or step == steps:
                print(f"{label} {step}/{steps} loss={loss:.4f} elapsed={time.perf_counter() - started:.1f}s",
                      flush=True)

    def warmup(self, rows):
        def loss(batch, step):
            targets = torch.tensor([row.target for row in batch])
            mode = step % 4
            if mode == 0:
                prompts = [row.reference for row in batch]
            elif mode == 1:
                prompts = [row.feedback[self.rng.randrange(3)] for row in batch]
            else:
                prompts = [row.prompt for row in batch]
            return self.supervised(prompts, targets)

        self.fit(rows, self.args.warmup, loss, "warm-up")

    def prepare_teachers(self, rows, warm):
        def sft(batch, _):
            return self.supervised([row.prompt for row in batch],
                                   torch.tensor([row.target for row in batch]))

        teacher = None
        experts = {}
        costs = {}
        self.rng.seed(self.args.seed + 2)
        for method in ("opd", "mopd"):
            consumers = [name for name in self.args.methods if name in EXTERNAL_TEACHER] if method == "opd" else [
                name for name in self.args.methods if name == "mopd"
            ]
            if not consumers:
                continue
            synchronize(self.device)
            started = time.perf_counter()
            tokens_before = self.sampled_tokens
            if method == "opd":
                restore(self.parameters, warm)
                self.fit(rows, self.args.teacher_steps, sft, "OPD teacher")
                teacher = snapshot(self.parameters)
            else:
                for domain in ("add", "multiply"):
                    restore(self.parameters, warm)
                    subset = [row for row in rows if row.domain == domain]
                    self.fit(subset, self.args.expert_steps, self.expert_loss, f"MOPD {domain} teacher")
                    experts[domain] = snapshot(self.parameters)
            synchronize(self.device)
            cost = (time.perf_counter() - started, self.sampled_tokens - tokens_before)
            for consumer in consumers:
                costs[consumer] = cost
        restore(self.parameters, warm)
        return teacher, experts, costs

    def reward_batch(self, batch):
        group = 4
        prompts = [row.prompt for row in batch for _ in range(group)]
        targets = torch.tensor([row.target for row in batch]).repeat_interleave(group, dim=0)
        traces = self.rollout(prompts, sample=True)
        correct = traces == targets
        rewards = (0.5 * correct.all(dim=1) + 0.25 * correct.sum(dim=1)).reshape(-1, group)
        return prompts, traces, rewards

    def action_logprobs(self, prompts, traces):
        first = self.symbol_lookup[traces[:, 0]].tolist()
        logits = self.score(prompts, first, constrained=True)
        return logits.log_softmax(-1).gather(-1, traces.to(self.device).unsqueeze(-1)).squeeze(-1)

    def reinforce_loss(self, batch, leave_one_out):
        prompts, traces, rewards = self.reward_batch(batch)
        if leave_one_out:
            others = (rewards.sum(dim=1, keepdim=True) - rewards) / (rewards.shape[1] - 1)
            rewards = rewards - others
        logps = self.action_logprobs(prompts, traces)
        return -(logps.sum(dim=1) * rewards.flatten().to(self.device)).mean()

    def expert_loss(self, batch, _):
        return self.reinforce_loss(batch, leave_one_out=True)

    def grpo_updates(self, batch, optimizer, epochs):
        prompts, traces, rewards = self.reward_batch(batch)
        advantage = (rewards - rewards.mean(1, keepdim=True)) / (rewards.std(1, keepdim=True) + 1e-4)
        advantage = advantage.flatten().to(self.device)[:, None]
        with torch.no_grad():
            old_logps = self.action_logprobs(prompts, traces)
        # Two passes per sampled group; beta=0 disables reference-policy KL.
        for _ in range(epochs):
            logps = self.action_logprobs(prompts, traces)
            ratio = (logps - old_logps).exp()
            clipped = ratio.clamp(0.8, 1.2)
            objective = torch.minimum(ratio * advantage, clipped * advantage)
            self.step(optimizer, -objective.mean())

    @torch.no_grad()
    def teacher_logits(self, method, batch, prompts, first, rollouts, teacher, experts, ema):
        if method == "opsd":
            return self.score([row.reference for row in batch], first)
        current = snapshot(self.parameters)
        try:
            if method in EXTERNAL_TEACHER:
                restore(self.parameters, teacher)
                return self.score(prompts, first, constrained=method in ACTION_OPD)
            if method == "sdpo":
                restore(self.parameters, ema)
                feedback = []
                for row, sampled in zip(batch, rollouts.tolist(), strict=True):
                    index = 0 if sampled[0] != row.target[0] else 1 if sampled[1] != row.target[1] else 2
                    feedback.append(row.feedback[index])
                return self.score(feedback, first)
            results = torch.empty(len(batch), 2, self.model.embed_tokens.num_embeddings,
                                  device=self.device)
            for domain, weights in experts.items():
                indices = [i for i, row in enumerate(batch) if row.domain == domain]
                if indices:
                    restore(self.parameters, weights)
                    logits = self.score([prompts[i] for i in indices], [first[i] for i in indices])
                    results[torch.tensor(indices, device=self.device)] = logits
            return results
        finally:
            restore(self.parameters, current)

    def train_student(self, method, rows, warm, teacher, experts):
        restore(self.parameters, warm)
        self.rng.seed(self.args.seed + 3)
        self.sampler.manual_seed(self.args.seed + 4)
        ema = snapshot(self.parameters) if method == "sdpo" else None

        if method == "grpo":
            optimizer = torch.optim.AdamW(self.parameters.values(), lr=self.args.lr)
            for step in range(0, self.args.steps, 2):
                batch = self.rng.choices(rows, k=self.args.batch_size)
                self.grpo_updates(batch, optimizer, min(2, self.args.steps - step))
            return

        def loss(batch, _):
            if method in ("reinforce", "rloo"):
                return self.reinforce_loss(batch, leave_one_out=method == "rloo")
            prompts = [row.prompt for row in batch]
            if method == "sft":
                return self.supervised(prompts, torch.tensor([row.target for row in batch]))
            rollouts = self.rollout(prompts, sample=True)
            first = self.symbol_lookup[rollouts[:, 0]].tolist()
            teacher_scores = self.teacher_logits(method, batch, prompts, first, rollouts,
                                                 teacher, experts, ema)
            student = self.score(prompts, first, constrained=method in ACTION_OPD).log_softmax(-1)
            target = teacher_scores.log_softmax(-1)
            if method == "opd_policy_gradient":
                return sampled_reverse_kl_loss(student, target, rollouts.to(self.device))
            if method == "opsd":
                mixture = student.logaddexp(target) - math.log(2)
                divergence = (student.exp() * (student - mixture)
                              + target.exp() * (target - mixture)) * 0.5
            else:
                divergence = student.exp() * (student - target)
            return divergence.sum(-1).mean()

        optimizer = torch.optim.AdamW(self.parameters.values(), lr=self.args.lr)
        started = time.perf_counter()
        for step in range(1, self.args.steps + 1):
            batch = self.rng.choices(rows, k=self.args.batch_size)
            value = self.step(optimizer, loss(batch, step))
            if ema is not None:
                with torch.no_grad():
                    for name, param in self.parameters.items():
                        ema[name].lerp_(param, 0.01)
            if step == 1 or step % max(1, self.args.steps // 4) == 0 or step == self.args.steps:
                print(f"{method} {step}/{self.args.steps} loss={value:.4f} "
                      f"elapsed={time.perf_counter() - started:.1f}s", flush=True)

    @torch.no_grad()
    def evaluate(self, rows):
        predictions = torch.cat([
            self.rollout([row.prompt for row in rows[start:start + self.args.eval_batch_size]], False)
            for start in range(0, len(rows), self.args.eval_batch_size)
        ])
        correct = predictions == torch.tensor([row.target for row in rows])
        exact = correct.all(dim=1)
        result = {"correct": int(exact.sum()), "n": len(rows), "exact": exact.float().mean().item(),
                  "final_token": correct[:, 1].float().mean().item()}
        for domain in ("add", "multiply"):
            belongs = torch.tensor([row.domain == domain for row in rows])
            if belongs.any():
                result[domain] = exact[belongs].float().mean().item()
        return result
