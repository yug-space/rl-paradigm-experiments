# /// script
# requires-python = ">=3.11"
# dependencies = ["torch==2.15.0", "huggingface-hub>=0.34,<2", "safetensors>=0.5,<1", "tokenizers>=0.21,<1", "numpy>=1.26,<3"]
# ///
"""Run the local SmolLM2 post-training benchmark with uv run pretrained_distill.py --output runs/trial."""

import argparse
import json
from pathlib import Path
import platform
import random
import statistics
import time

from huggingface_hub import hf_hub_download
from safetensors.torch import save_file
from tokenizers import Tokenizer
import torch

from methods import ACTION_OPD, Experiment, make_data, synchronize
from smollm2 import add_adapters, load_backbone, snapshot

MODEL_ID = "HuggingFaceTB/SmolLM2-135M"
REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
PRIMARY = ("opd", *ACTION_OPD, "opsd", "sdpo", "reinforce", "rloo", "grpo")
METHODS = (*PRIMARY, "mopd", "sft")


@torch.no_grad()
def benchmark_projection(experiment, rows, pairs=16):
    """Time two full forward passes for a fixed sampled prefix, alternating execution order."""
    selected = random.Random(2026).sample(rows, min(experiment.args.eval_batch_size, len(rows)))
    prompts = [row.prompt for row in selected]
    first = [experiment.symbol_ids[i % len(experiment.symbol_ids)] for i in range(len(selected))]

    def forward(sliced):
        logits = experiment.score(prompts, first, constrained=sliced)
        return logits if sliced else logits.index_select(-1, experiment.symbols)

    # Warm both paths and check that the allowed actions have equivalent scores.
    dense, sliced = forward(False), forward(True)
    max_diff = (dense - sliced).abs().max().item()
    agree = (dense.argmax(-1) == sliced.argmax(-1)).float().mean().item()
    durations = {"full_head": [], "sliced_head": []}
    for i in range(pairs):
        for use_slice in ((False, True) if i % 2 == 0 else (True, False)):
            synchronize(experiment.device)
            start = time.perf_counter()
            forward(use_slice)
            synchronize(experiment.device)
            durations["sliced_head" if use_slice else "full_head"].append(time.perf_counter() - start)
    return {"prompts": len(selected), "positions_per_prompt": 2, "paired_trials": pairs,
            "durations_seconds": durations, "max_abs_logit_difference": max_diff,
            "greedy_action_agreement": agree,
            "full_over_sliced": statistics.median(durations["full_head"]) /
                                statistics.median(durations["sliced_head"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=48)
    parser.add_argument("--teacher-steps", type=int, default=48)
    parser.add_argument("--expert-steps", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--eval-limit", type=int, default=0, help="0 evaluates all 534 held-out prompts")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--adapter-layers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--checkpoint", type=Path, help="Local directory with the base safetensors and tokenizer")
    parser.add_argument("--output", type=Path, required=True, help="New directory for metrics and adapters")
    parser.add_argument("--rollout-head", choices=("dense", "sliced"), default="sliced",
                        help="Project all vocabulary entries or only allowed symbols during generation")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(PRIMARY))
    args = parser.parse_args()
    if len(set(args.methods)) != len(args.methods):
        parser.error("Select each method once")
    for name in ("steps", "warmup", "teacher_steps", "expert_steps", "batch_size",
                 "eval_batch_size", "rank", "adapter_layers", "lr"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.eval_limit < 0:
        parser.error("--eval-limit must be nonnegative")
    if args.output.exists():
        parser.error("--output must point to a new directory")

    chosen = args.device
    if chosen == "auto":
        chosen = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(chosen)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    checkpoint = args.checkpoint
    if checkpoint is None:
        files = ("config.json", "model.safetensors", "tokenizer.json")
        cached = [hf_hub_download(MODEL_ID, name, revision=REVISION) for name in files]
        checkpoint = Path(cached[0]).parent
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    model, config = load_backbone(checkpoint, device)
    if args.adapter_layers > len(model.layers):
        parser.error("--adapter-layers exceeds the model layer count")
    base_size = sum(param.numel() for param in model.parameters())
    parameters = add_adapters(model, args.rank, args.adapter_layers)
    experiment = Experiment(model, parameters, tokenizer, args, device)
    train, held_out = make_data(tokenizer)
    if args.eval_limit:
        held_out = random.Random(42).sample(held_out, min(args.eval_limit, len(held_out)))
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = {
        "model": MODEL_ID, "revision": REVISION,
        "base_parameters": base_size, "trainable_parameters": sum(p.numel() for p in parameters.values()),
        "architecture": {key: config[key] for key in ("num_hidden_layers", "hidden_size",
                          "intermediate_size", "num_attention_heads", "num_key_value_heads", "vocab_size")},
        "device": chosen, "dtype": str(model.embed_tokens.weight.dtype), "torch_version": torch.__version__,
        "train_examples": len(train), "eval_examples": len(held_out),
        "rollout": "Two autoregressive tokens restricted to 0–9 and A (10).",
        "distillation": "Full vocabulary for OPD, OPSD, SDPO and MOPD. Action-KL and sampled policy-gradient OPD normalize over 11 legal actions.",
        "settings": {k: v for k, v in vars(args).items() if k not in ("output", "checkpoint")},
        "system": platform.system(), "machine": platform.machine(),
    }
    print(json.dumps(metadata, default=str), flush=True)
    metrics_path = args.output / "metrics.jsonl"
    with metrics_path.open("w") as metrics:
        def report(record):
            line = json.dumps(record, default=str)
            print(line, flush=True)
            print(line, file=metrics, flush=True)

        report({"setup": metadata})
        report({"method": "pretrained", **experiment.evaluate(held_out)})
        report({"projection_benchmark": benchmark_projection(experiment, held_out)})
        synchronize(device)
        started = time.perf_counter()
        experiment.warmup(train)
        synchronize(device)
        warmup_seconds = time.perf_counter() - started
        warm = snapshot(parameters)
        report({"method": "warmup", "seconds": warmup_seconds, **experiment.evaluate(held_out)})
        teacher, experts, costs = experiment.prepare_teachers(train, warm)
        # Rotate by seed to reduce fixed-order effects in wall-clock comparisons.
        order = args.methods.copy()
        random.Random(args.seed).shuffle(order)
        for method in order:
            synchronize(device)
            started = time.perf_counter()
            tokens_before = experiment.sampled_tokens
            experiment.train_student(method, train, warm, teacher, experts)
            synchronize(device)
            student_seconds = time.perf_counter() - started
            student_tokens = experiment.sampled_tokens - tokens_before
            prep_seconds, prep_tokens = costs.get(method, (0.0, 0))
            scores = experiment.evaluate(held_out)
            save_file({name: param.cpu() for name, param in snapshot(parameters).items()},
                      args.output / f"{method}.safetensors",
                      metadata={"base_model": MODEL_ID, "revision": REVISION, "method": method})
            report({"method": method, **scores, "student_updates": args.steps,
                    "student_seconds": student_seconds, "teacher_seconds": prep_seconds,
                    "training_seconds": warmup_seconds + prep_seconds + student_seconds,
                    "student_rollout_tokens": student_tokens, "teacher_rollout_tokens": prep_tokens})


if __name__ == "__main__":
    main()
