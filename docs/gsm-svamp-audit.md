# GSM8K to SVAMP implementation audit

We loaded 134,515,008 pretrained parameters from SmolLM2-135M. The local decoder has 30 layers, hidden size 576, nine query heads, three key/value heads and feed-forward width 1,536. Only the 122,880 rank-8 query/value adapter parameters on its last eight layers were trainable. [Pinned model](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2)

Training draws questions with replacement from all 7,473 GSM8K main training rows. Evaluation uses all 1,000 questions in the original SVAMP release. The runner checks exact tokenized question overlap and unique SVAMP IDs. Possible exposure during base-model pretraining is unknown. [GSM8K](https://huggingface.co/datasets/openai/gsm8k) · [SVAMP](https://github.com/arkilpatel/SVAMP)

## Results

Each seed column counts correct answers out of 1,000. Efficiency is the gain in SVAMP accuracy over the frozen model (1.00%), in percentage points per actual training minute. Time includes any final step discarded at the deadline.

| Method | Seed 7 | Seed 17 | Seed 27 | Mean accuracy | Mean training seconds | Gain (pp/min) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RLOO | 21 | 25 | 64 | 3.67% | 30.46 | +5.25 |
| SDPO | 28 | 27 | 21 | 2.53% | 30.19 | +3.05 |
| REINFORCE | 22 | 11 | 29 | 2.07% | 30.61 | +2.09 |
| GRPO | 21 | 11 | 17 | 1.63% | 30.43 | +1.25 |
| OPD, full vocabulary | 11 | 10 | 11 | 1.07% | 30.64 | +0.13 |
| OPD, action KL | 11 | 10 | 11 | 1.07% | 30.63 | +0.13 |
| OPD, sampled policy gradient | 10 | 9 | 10 | 0.97% | 30.57 | -0.07 |
| OPSD | 0 | 0 | 0 | 0.00% | 30.22 | -1.99 |

RLOO had the highest mean accuracy and gain per minute. SDPO led on seeds 7 and 17. RLOO’s seed 27 supplied the largest gain and predicted exactly `1` on 566 questions. Those predictions account for 58 of its 64 correct answers. Always answering `4`, the modal answer in GSM8K training, gets 39/1,000 on SVAMP (3.90%), higher than every trained method’s three-seed mean.

The observed RLOO–SDPO gap was 1.13 percentage points. Resampling the 1,000 questions with replacement 10,000 times while keeping predictions from all three seeds paired gave a 95% percentile interval of 0.37 to 1.90 points. This interval conditions on the three trained seeds and excludes uncertainty from retraining.

## Objective checks

| Method | Update used here | Reference |
| --- | --- | --- |
| OPD | Reverse KL from student to frozen teacher across the full vocabulary at student-sampled prefixes | [Generalized knowledge distillation](https://arxiv.org/abs/2306.13649) |
| OPD action KL | The same reverse KL with both policies normalized over the 13 legal output actions | [OPD](https://thinkingmachines.ai/blog/on-policy-distillation/) |
| OPD policy gradient | Detached per-token log teacher/student probability ratio times the sampled student log probability, on the same 13-action support | [OPD](https://thinkingmachines.ai/blog/on-policy-distillation/) |
| OPSD | A second pass with the worked GSM8K solution supplies a detached target. The student minimizes symmetric Jensen–Shannon divergence | [Self-Distilled Reasoner, §3.2](https://arxiv.org/html/2601.18734v2#S3.SS2) |
| SDPO | Reverse KL to an EMA teacher conditioned on first-character verifier feedback. The teacher moves 1% toward the updated student weights | [SDPO, §2 and Appendix A](https://arxiv.org/html/2601.20802#S2) |
| REINFORCE | Binary exact-number reward times summed log probabilities of the sampled answer, averaged over trajectories | [REINFORCE-style optimization](https://arxiv.org/abs/2402.14740) |
| RLOO | The same policy gradient with the mean reward of the other three trajectories subtracted | [RLOO](https://arxiv.org/abs/2402.14740) |
| GRPO | Four completions, within-question standardized rewards, two optimizer passes, token-wise old-policy ratios clipped to [0.8, 1.2], response-length averaging, and reference KL coefficient zero | [DeepSeekMath](https://arxiv.org/abs/2402.03300) · [TRL GRPO](https://huggingface.co/docs/trl/grpo_trainer) |

These are adaptations to direct numeric generation. The legal actions are ten digits, period, minus sign and newline. Generation ends at newline or 12 tokens. Partial and malformed outputs receive zero reward when they fail exact numeric matching. A syntactically valid number at the length cap is scored normally. Full-vocabulary distillers use the numeric behavior policy for generation and full-vocabulary distributions for scoring. Only the two action-normalized OPD objectives form a matched estimator pair. Reward-trained methods use one binary outcome reward, four samples per training question and zero reference KL. SDPO’s first-error character feedback is specific to the experiment.

## Budget and evaluation

Each student starts from the pretrained checkpoint with fresh adapters. The three OPD variants use a same-size teacher first trained with RLOO for 7.5 seconds on GSM8K, charged to each variant’s 30-second allowance. The other five methods use all 30 seconds for student updates. Phases synchronize the GPU, retain updates completed by the cutoff and discard an update that crosses it. Recorded runtime includes that final attempt. Data loading, checkpoint export and evaluation are outside training time. The teacher’s short training budget limits the conclusions about transfer from a stronger teacher.

Every method receives the same question-only prompt and greedy numeric decoding at evaluation. Exact match uses decimal equality after numeric normalization. Scores measure this direct-answer protocol on SVAMP. The run does not evaluate generated mathematical explanations or establish equivalence to authors’ large-scale training recipes.

## Executable checks

The regression suite exercises the actual update paths using independent categorical KL, Jensen–Shannon and policy-gradient calculations. It checks padding masks with variable response lengths, teacher detachment, parameter restoration, EMA updates, both GRPO clipping directions, decimal parsing and cached generation against uncached causal forwards with unequal prompt lengths. All 24,000 predictions were re-scored against the public answer key. Reloading the three RLOO adapters reproduced all 3,000 saved answers exactly. A deterministic deadline test verifies that an optimizer step finishing late is rolled back. [Tests](../tests/test_gsm_svamp.py) · [Runner](../gsm_svamp.py)

Run from the repository root with `uv run gsm_svamp.py --output runs/gsm-svamp/new-trial` on an Apple Silicon Mac with MPS. The script downloads the pinned checkpoint and dataset revisions on first use. Wall-clock budgets allow the number of optimizer updates to vary with local load.

On two arithmetic prompts in float32 on CPU, the local backbone and Hugging Face’s reference model agreed on the top token at all 38 input positions. Maximum absolute difference over every vocabulary logit was 0.000050. The timed experiment ran on Apple M4 Pro, 24 GiB unified memory, using PyTorch MPS with bfloat16 backbone weights and float32 adapters.

To verify a completed run, use `uv run gsm_svamp.py --output runs/gsm-svamp/new-trial --rescore`. This checks all 24 result files, checkpoint presence, run identities, question IDs, budgets and exact numeric answers.
