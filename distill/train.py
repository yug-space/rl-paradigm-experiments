"""Shared initialization and an off-policy supervised baseline."""

import argparse
import copy
import json
import time

import torch
from torch.nn import functional as F

from .experts import routed_loss, train_experts
from .model import Decoder, rollout, score
from .objectives import js_divergence, reverse_kl
from .task import ADD, DOMAINS, MOD, MUL, dataset, draw, feedback_prompt, prompt, reference_prompt


def update(model, optimizer, loss):
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()


def supervised(model, prefix, targets):
    return F.cross_entropy(score(model, prefix, targets).flatten(0, 1), targets.flatten())


def warmup(model, rows, targets, steps, size, rng):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    for i in range(steps):
        batch, answers = draw(rows, targets, size, rng)
        # Teach the tiny decoder the three prompt formats without using holdout.
        if i % 4 < 2:
            prefix = prompt(batch)
        elif i % 4 == 2:
            prefix = reference_prompt(batch, answers)
        else:
            attempts = torch.randint(MOD, answers.shape, device=answers.device, generator=rng)
            prefix = feedback_prompt(batch, answers, attempts)
        update(model, optimizer, supervised(model, prefix, answers))


@torch.no_grad()
def evaluate(model, rows, targets):
    predictions = torch.cat([rollout(model, prompt(part)) for part in rows.split(128)])
    correct = predictions == targets
    return {
        "exact": correct.all(dim=1).float().mean().item(),
        "final": correct[:, -1].float().mean().item(),
        **{name: correct[rows[:, 0] == op].all(dim=1).float().mean().item()
           for name, op in zip(DOMAINS, (ADD, MUL))},
    }


@torch.no_grad()
def freeze(model):
    return model.requires_grad_(False).eval()


def fit_teacher(base, rows, targets, steps, size, rng):
    teacher = copy.deepcopy(base)
    optimizer = torch.optim.AdamW(teacher.parameters(), lr=0.002)
    for _ in range(steps):
        batch, answers = draw(rows, targets, size, rng)
        update(teacher, optimizer, supervised(teacher, prompt(batch), answers))
    return freeze(teacher)


def distill_loss(student, teacher, prefix, teacher_prefix, completion, objective):
    with torch.no_grad():
        teacher_logits = score(teacher, teacher_prefix, completion)
    return objective(score(student, prefix, completion), teacher_logits)


@torch.no_grad()
def update_ema(teacher, student, decay):
    for teacher_param, student_param in zip(teacher.parameters(), student.parameters()):
        teacher_param.lerp_(student_param, 1.0 - decay)


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = torch.Generator(device=args.device).manual_seed(args.seed)
    train_rows, train_targets, eval_rows, eval_targets = dataset(torch.device(args.device))
    base = Decoder().to(args.device)
    warmup(base, train_rows, train_targets, args.warmup, args.batch_size, rng)
    baseline = evaluate(base, eval_rows, eval_targets)
    sources = {}
    source_metrics = {}
    teacher = None
    experts = None
    if "opd" in args.method:
        teacher_rng = torch.Generator(device=args.device).manual_seed(args.seed + 2)
        teacher = fit_teacher(base, train_rows, train_targets, args.teacher_steps,
                              args.batch_size, teacher_rng)
        source_metrics["opd"] = evaluate(teacher, eval_rows, eval_targets)
    if "mopd" in args.method:
        expert_rng = torch.Generator(device=args.device).manual_seed(args.seed + 4)
        experts = train_experts(base, train_rows, train_targets, args.expert_steps,
                                args.batch_size, expert_rng, update)
        source_metrics["mopd"] = {
            name: evaluate(experts[op], eval_rows, eval_targets)[name]
            for name, op in zip(DOMAINS, (ADD, MUL))
        }
    sources["opd"] = args.teacher_steps
    sources["mopd"] = 2 * args.expert_steps
    for method in args.method:
        rng.manual_seed(args.seed + 1)
        rollout_rng = torch.Generator(device=args.device).manual_seed(args.seed + 3)
        model = copy.deepcopy(base)
        ema = freeze(copy.deepcopy(model)) if method == "sdpo" else None
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        start = time.perf_counter()
        for _ in range(args.steps):
            rows, targets = draw(train_rows, train_targets, args.batch_size, rng)
            prefix = prompt(rows)
            if method == "sft":
                loss = supervised(model, prefix, targets)
            else:
                completion = rollout(model, prefix, rollout_rng)
                if method == "opd":
                    loss = distill_loss(model, teacher, prefix, prefix, completion, reverse_kl)
                elif method == "opsd":
                    privileged = reference_prompt(rows, targets)
                    loss = distill_loss(model, model, prefix, privileged, completion, js_divergence)
                elif method == "sdpo":
                    feedback = feedback_prompt(rows, targets, completion)
                    loss = distill_loss(model, ema, prefix, feedback, completion, reverse_kl)
                else:
                    loss = routed_loss(model, experts, rows, prefix, completion)
            update(model, optimizer, loss)
            if ema is not None:
                update_ema(ema, model, args.ema_decay)
        if args.device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        print(json.dumps({"method": method, "seed": args.seed, "device": args.device,
                          "eval_examples": len(eval_rows), "steps": args.steps,
                          "batch_size": args.batch_size, "warmup_steps": args.warmup,
                          "student_update_seconds": round(elapsed, 4), "before": baseline,
                          "student_rollout_tokens": 2 * args.steps * args.batch_size if method != "sft" else 0,
                          "teacher_preparation_steps": sources.get(method, 0),
                          "teacher_eval": source_metrics.get(method),
                          "after": evaluate(model, eval_rows, eval_targets)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", nargs="+", choices=["sft", "opd", "opsd", "sdpo", "mopd"], default=["sft"])
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--teacher-steps", type=int, default=480)
    parser.add_argument("--expert-steps", type=int, default=160)
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument("--warmup", type=int, default=240)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    for name in ("steps", "teacher_steps", "expert_steps", "warmup", "batch_size", "threads"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if not 0 <= args.ema_decay < 1:
        parser.error("--ema-decay must be in [0, 1)")
    run(args)


if __name__ == "__main__":
    main()
