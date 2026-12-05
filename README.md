# On-policy distillation from scratch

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
