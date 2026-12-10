"""Arithmetic traces and student training objectives."""

from dataclasses import dataclass
from functools import partial
from itertools import product
import random
import time

import torch
from torch import nn

from algorithms import (
    grpo,
    mopd,
    opd,
    opd_action_kl,
    opd_policy_gradient,
    opsd,
    reinforce,
    rloo,
    sdpo,
    sft,
)
from algorithms.opd_policy_gradient import sampled_reverse_kl_loss as sampled_reverse_kl_loss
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
            return sft.cross_entropy(self, prompts, targets)

        self.fit(rows, self.args.warmup, loss, "warm-up")

    def prepare_teachers(self, rows, warm):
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
                self.fit(
                    rows, self.args.teacher_steps,
                    lambda batch, _: sft.loss(self, batch), "OPD teacher",
                )
                teacher = snapshot(self.parameters)
            else:
                experts = mopd.train_experts(self, rows, warm)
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

    def train_student(self, method, rows, warm, teacher, experts):
        restore(self.parameters, warm)
        self.rng.seed(self.args.seed + 3)
        self.sampler.manual_seed(self.args.seed + 4)
        ema = snapshot(self.parameters) if method == "sdpo" else None

        if method == "grpo":
            grpo.train(self, rows)
            return

        objective = {
            "opd": partial(opd.loss, teacher=teacher),
            "opd_action_kl": partial(opd_action_kl.loss, teacher=teacher),
            "opd_policy_gradient": partial(opd_policy_gradient.loss, teacher=teacher),
            "opsd": opsd.loss,
            "sdpo": partial(sdpo.loss, ema=ema),
            "mopd": partial(mopd.loss, experts=experts),
            "reinforce": reinforce.loss,
            "rloo": rloo.loss,
            "sft": sft.loss,
        }[method]

        optimizer = torch.optim.AdamW(self.parameters.values(), lr=self.args.lr)
        started = time.perf_counter()
        for step in range(1, self.args.steps + 1):
            batch = self.rng.choices(rows, k=self.args.batch_size)
            value = self.step(optimizer, objective(self, batch))
            if ema is not None:
                sdpo.update_teacher(ema, self.parameters)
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
