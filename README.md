# On-policy training experiments

[Read the experiment write-up and browse all ten implementations](docs/post-training-experiments.md).

## SmolLM2-135M benchmark

Three Python files run the comparison on a pinned, pretrained SmolLM2 checkpoint.

| File | Contents |
| --- | --- |
| [smollm2.py](smollm2.py) | Causal grouped-query attention, rotary embeddings, decoder blocks, pretrained weight loading and LoRA |
| [methods.py](methods.py) | Modular arithmetic tasks, reward and distillation objectives, rollout sampling and exact-match scoring |
| [pretrained_distill.py](pretrained_distill.py) | CLI, synchronized timings, output-head microbenchmark, adapter export and per-run JSONL |

The student generates an intermediate residue and a final residue. Both must be correct for exact match. The split contains 2,128 training and 534 held-out prompts. The two operations are modular addition and multiplication, followed by addition, all modulo 11. Both output tokens are restricted to an 11-symbol alphabet. The original distillation methods compare the full 49,152-token distributions at each student prefix. Two additional OPD variants use the same 11-action distribution as the rollout sampler.

Use Python 3.11 or later and uv. This command reproduces the evaluation schedule. The first invocation downloads the pinned base weights. Each output directory must be new.

```sh
run_suite () {
  seed="$1"
  tag="$2"
  head="$3"
  shift 3
  uv run pretrained_distill.py --seed "$seed" --output "runs/$tag-$seed" \
    --rollout-head "$head" --methods "$@" --warmup 120 --teacher-steps 120 \
    --expert-steps 64 --steps 80 --batch-size 16 --eval-batch-size 64
}
for seed in 7 17 27; do
  run_suite "$seed" comparison sliced opd opsd sdpo reinforce rloo grpo mopd sft
done
for seed in 7 17 27; do
  run_suite "$seed" variants sliced opd_action_kl opd_policy_gradient
done
run_suite 7 dense dense opd opsd sdpo reinforce rloo grpo mopd sft
run_suite 7 dense-variants dense opd_action_kl opd_policy_gradient
```

All methods start from the same supervised warm-up for a given seed. Rank-8 adapters train the query and value projections in the final eight attention layers. Each student receives 80 optimizer updates. The default selection includes the three OPD objectives, OPSD, SDPO, REINFORCE, RLOO and GRPO. The command above also measures the multi-teacher method and the supervised control.

| Method | Signal used for the student update |
| --- | --- |
| OPD | Full-vocabulary reverse KL to a separate teacher given 120 extra supervised updates |
| OPD action KL | Exact reverse KL on the 11 legal actions, with the same frozen OPD teacher |
| OPD policy gradient | Use the sampled action’s detached teacher-minus-student log probability as its per-token advantage on the same 11-action policy |
| OPSD | Jensen–Shannon divergence to the same weights given the verified solution |
| SDPO | Reverse KL to an EMA self-teacher given the first-error correction or a pass signal |
| REINFORCE | Sample four traces per prompt and weight the log probability of each trace by its reward |
| RLOO | Subtract the mean reward of the other three traces from each trace's reward |
| GRPO | Standardize four rewards within each prompt group and apply a clipped token-wise policy ratio, with clip width 0.2 and reference KL coefficient zero |
| MOPD | Independently train two domain teachers with RLOO for 64 updates each, then route each student trace to the matching teacher |
| SFT | Cross-entropy against both correct trace tokens |

The sampled OPD variant follows the token-local log-ratio update described by Thinking Machines. At a fixed prefix, its expected gradient matches exact reverse KL on the same action set. The action-KL control lets us compare the two estimators with identical normalization, teacher preparation and student update budgets. [On-policy distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)

Reward-based methods receive 0.25 per correct symbol and another 0.5 for an exact trace. GRPO makes two updates on the same sampled group. This gives 40 collection rounds at the 80-update budget. REINFORCE and RLOO each collect 80 fresh groups. The student update count is matched across methods. Rollout counts and supervision budgets vary. [GRPO paper](https://arxiv.org/abs/2402.03300) · [RLOO paper](https://arxiv.org/abs/2402.14740)

Training time includes shared warm-up, method-specific teacher preparation and student updates. Evaluation, weight download, disk writes and the microbenchmark are excluded. The microbenchmark measures a full model forward at two fixed scoring positions, projecting onto all vocabulary entries or just the 11 allowed symbols. The dense training ablation changes the output projection used to generate symbols. The scoring and optimization objectives for a given method stay identical across both modes. The microbenchmark warms both paths, synchronizes the device, alternates order for 16 measurement pairs and records logit differences and greedy action agreement.

## Measured results

The experiment ran on an Apple M4 Pro with PyTorch 2.15.0 and MPS. All ten methods ran on the same 534 held-out problems for each of seeds 7, 17 and 27. The accuracy gain column is the paired change in percentage points from that seed’s warm-up. Times are arithmetic means in seconds. The rollout count includes any teacher preparation. [Per-seed scores, timings and settings](docs/smollm2-efficiency.json) · [Saved adapters and raw logs](https://github.com/yug-space/on-policy-distillation/releases/tag/smollm2-efficiency-v1)

| Method | Correct, seeds 7 / 17 / 27 | Mean exact | Gain (pp) | Student (s) | Teacher prep (s) | Total training (s) | Sampled tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OPD, full vocabulary | 53 / 55 / 55 | 10.17% | +0.69 | 11.96 | 6.96 | 27.01 | 2,560 |
| OPD, exact action KL | 58 / 58 / 59 | 10.92% | +1.44 | 10.69 | 5.52 | 22.82 | 2,560 |
| OPD, sampled policy gradient | 52 / 59 / 57 | 10.49% | +1.00 | 10.63 | 5.52 | 22.76 | 2,560 |
| OPSD | 37 / 24 / 37 | 6.12% | -3.37 | 13.16 | 0.00 | 21.24 | 2,560 |
| SDPO | 47 / 52 / 48 | 9.18% | -0.31 | 11.82 | 0.00 | 19.90 | 2,560 |
| REINFORCE | 66 / 64 / 46 | 10.99% | +1.50 | 24.95 | 0.00 | 33.03 | 10,240 |
| RLOO | 64 / 64 / 48 | 10.99% | +1.50 | 27.60 | 0.00 | 35.68 | 10,240 |
| GRPO | 37 / 48 / 52 | 8.55% | -0.94 | 21.79 | 0.00 | 29.87 | 5,120 |
| MOPD | 67 / 52 / 63 | 11.36% | +1.87 | 13.55 | 39.14 | 60.77 | 18,944 |
| SFT | 64 / 56 / 59 | 11.17% | +1.69 | 4.18 | 0.00 | 12.26 | 0 |

### Output projection timing

Across 128 alternating measurement pairs, the median dense-to-sliced forward time ratio was 1.030×. Minimum greedy action agreement was 100.0%. The largest absolute difference between the retained logits was 0. Each forward processed 64 prompts at two positions.

The table below compares full student-update time across separate seed-7 training runs. A ratio above one favors slicing. Training times can also vary with kernel warm-up, thermal conditions and background activity. The forward benchmark alternated the order of the two configurations. The full training comparison used one run per configuration. SFT uses the same supervised student update in both runs, so its timing variation provides a control for run-to-run noise.

| Method | Dense student (s) | Sliced student (s) | Dense / sliced | Correct, dense / sliced |
| --- | ---: | ---: | ---: | --- |
| OPD, full vocabulary | 11.44 | 12.52 | 0.914× | 53 / 53 |
| OPD, exact action KL | 11.29 | 10.84 | 1.041× | 58 / 58 |
| OPD, sampled policy gradient | 10.21 | 10.48 | 0.974× | 52 / 52 |
| OPSD | 11.81 | 12.79 | 0.923× | 37 / 37 |
| SDPO | 11.91 | 11.33 | 1.051× | 47 / 47 |
| REINFORCE | 24.24 | 26.05 | 0.931× | 66 / 66 |
| RLOO | 24.25 | 31.77 | 0.763× | 64 / 64 |
| GRPO | 20.71 | 21.52 | 0.962× | 37 / 37 |
| MOPD | 12.68 | 12.72 | 0.997× | 67 / 67 |
| SFT | 3.69 | 3.29 | 1.121× | 64 / 64 |

Each of the 40 exported adapters was loaded into the pinned base model and scored again on all 534 prompts. The replay matched exact, final-token and per-domain scores for every adapter.

## Original tiny Transformer experiment

Four post-training algorithms in one small PyTorch codebase. The student generates its own continuation. Each method changes the teacher or the extra context it uses to score the next token.

![Four teacher branches feeding one student training loop](docs/distillation-loop.png)

[Editable Excalidraw](docs/distillation-loop.excalidraw) · [Research notes](docs/research.md) · [Illustrated X thread](docs/illustrated-thread.md) · [Copy-ready posts](docs/thread.txt)

## Run it

Python 3.10+ and PyTorch. The model, vocabulary, data and verifier are local. The run downloads zero checkpoints or datasets.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m distill.train --method sft opd opsd sdpo mopd
python -m unittest discover -s tests
```

Each method emits one JSON row with before/after held-out accuracy, per-domain exact match and elapsed student-update time. Use `--device cuda` for CUDA. For a quick CPU run, append `--warmup 2 --teacher-steps 2 --expert-steps 2 --steps 2 --batch-size 4`.

## Read the commits in order

| Stage | Commit | Training signal |
| --- | --- | --- |
| SFT | `a7c47a2` | Cross-entropy on the known trace |
| OPD | `7983549` | Frozen joint teacher scores student prefixes with reverse KL |
| OPSD | `3c66989` | Same weights, verified reference trace in teacher context, symmetric JSD |
| SDPO | `9b5cb38` | Verifier feedback from this attempt, EMA teacher and reverse KL |
| MOPD | `56c99d9` | One independently RL-trained specialist per domain, reverse KL |

`git log --reverse --oneline` shows the complete history. Inspect a method with `git show <commit>`.

## Experiment

The decoder generates two tokens for each modular arithmetic task, an intermediate value and a final value. Addition and multiplication form the two domains. A shared warm-up teaches the model to use plain, reference and feedback prompt formats. After warm-up, all methods start from the same student checkpoint for a given seed. The held-out split groups swapped operands together.

This is a controlled miniature of the training mechanics. Each method gets 200 student updates by default. Teacher training adds separate compute for OPD and MOPD. Exact match requires both generated tokens to be correct, including the intermediate value. See the research notes for what this comparison can establish.

### Measured on CPU

Mean exact trace accuracy on 534 held-out prompts across seeds 7, 17, and 27. Each run used PyTorch 2.15.0 on macOS ARM64 and the default settings.

| Method | Mean exact | Add exact | Multiply exact | Exact across seeds |
| --- | ---: | ---: | ---: | ---: |
| Shared warm-up | 36.8% | 39.5% | 34.2% | 32.4% to 44.9% |
| SFT | 93.6% | 97.1% | 90.0% | 90.6% to 95.1% |
| OPD | 83.6% | 91.6% | 75.5% | 81.6% to 86.5% |
| OPSD | 44.3% | 45.8% | 42.7% | 7.3% to 83.0% |
| SDPO | 30.3% | 30.6% | 30.0% | 27.2% to 36.0% |
| MOPD | 71.3% | 78.9% | 63.8% | 63.7% to 75.7% |

SFT led this toy run. OPD was the strongest distillation method, and OPSD was sensitive to seed. The comparison uses different supervision and teacher preparation budgets. [Raw JSONL](docs/benchmark.jsonl)

```sh
for seed in 7 17 27; do
  python -m distill.train --method sft opd opsd sdpo mopd --seed "$seed"
done > benchmark.jsonl
```
