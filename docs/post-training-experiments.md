# I ran ten post-training setups on a 135M model. What did each one learn?

A model gets the first step of an arithmetic problem wrong. What should the training signal say next? A reward can tell the model how much of the attempt was correct. A teacher can score possible next tokens given the mistake. I implemented both approaches and ran them on the same small model to see how those different signals behaved.

## One problem, ten ways to train

Take `(3 × 5) + 2` modulo 11. The correct two-token trace is `[4, 6]`. If the student writes `[5, 7]`, a distillation teacher scores the second token after the student's actual `5`. Supervised fine-tuning trains the second step after the correct `4`. The reward methods sample several traces and compare them against the verified answer.

| Setup | What drives the update |
| --- | --- |
| [SFT](../algorithms/sft.py) | Cross-entropy on the correct trace, with the correct first token supplied when predicting the second. |
| [REINFORCE](../algorithms/reinforce.py) | The verified reward weights the log probability of the sampled trace. |
| [RLOO](../algorithms/rloo.py) | Each trace's reward is compared with the average reward of the other traces for that prompt. |
| [GRPO](../algorithms/grpo.py) | Rewards are standardized within each prompt's group. Two optimizer passes use a clipped probability ratio over the same samples. |
| [OPD](../algorithms/opd.py) | A frozen teacher scores student-generated prefixes. The student minimizes reverse KL over the full vocabulary. |
| [OPD with exact action KL](../algorithms/opd_action_kl.py) | The same teacher and reverse KL, with both distributions normalized over the 11 legal arithmetic symbols. |
| [OPD with sampled policy gradient](../algorithms/opd_policy_gradient.py) | On the same 11-symbol support, the sampled token's teacher-minus-student log probability becomes its advantage. |
| [OPSD](../algorithms/opsd.py) | The same model gets the verified trace in its teacher prompt. Jensen–Shannon divergence compares the student and teacher distributions. |
| [SDPO](../algorithms/sdpo.py) | A moving average of the student sees verifier feedback on the attempt, including the first wrong token and its correction. |
| [MOPD](../algorithms/mopd.py) | An addition specialist and a multiplication specialist are trained separately with RLOO. The operation in the prompt selects the frozen teacher. |

The first experiment used a tiny Transformer trained from scratch on modular arithmetic. SFT reached **93.6%** exact match from a **36.8%** warm-up. Single-teacher OPD reached **83.6%**, and MOPD reached **71.3%**. OPSD averaged **44.3%**, with individual seeds ranging from **7.3% to 83.0%**. Looking at a single seed would have given me a very different account of the same method. [Tiny Transformer results](benchmark.jsonl)

## What changed with pretrained SmolLM2?

I repeated the arithmetic experiment on SmolLM2-135M with LoRA. For each of three seeds, all ten setups started from the same supervised warm-up and got 80 student updates. We scored exact two-token traces on 534 held-out problems. Teacher preparation and rollout counts varied by method, so I recorded those costs alongside accuracy.

MOPD had the highest mean accuracy at **11.36%**. SFT was close at **11.17%**, taking **12.3 seconds** of total training on average versus **60.8 seconds** for MOPD. REINFORCE and RLOO tied at **10.99%**. Exact action-space OPD reached **10.92%**, sampled OPD **10.49%**, and full-vocabulary OPD **10.17%**. These are small differences from three seeds. The MOPD result also mixes two changes: the specialist teachers use reward-based training, while the single OPD teacher uses supervised training. [Scores, timing, and rollout counts](smollm2-efficiency.json)

## The word-problem test exposed a shortcut

Next I trained on GSM8K and evaluated on all 1,000 SVAMP problems. This sweep started from the pretrained checkpoint, used eight setups, and gave each method a 30-second training allowance per seed. The model generated only a numeric answer.

RLOO led at **3.67%** mean exact match. SDPO came next at **2.53%**. A predictor that always returned **4**, the most common answer in the GSM8K training data, scored **3.90%**. On RLOO's best seed, the model answered **1** on **566** questions. Those guesses accounted for **58 of its 64** correct answers. Seeing the predictions made it clear how much of the score came from one repeated answer. [SVAMP protocol and per-seed results](gsm-svamp-audit.md)

If I ran this again, I'd match teacher training and compute before testing whether specialists help. On word problems, I'd keep the constant-answer baseline and publish answer frequencies next to accuracy. A method can climb the leaderboard simply by repeating a number that happens to be common.

[Run the benchmark and inspect the raw arithmetic results](../README.md)
