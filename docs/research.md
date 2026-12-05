# How on-policy distillation works

The first design decision is which prefixes the student learns from. With SFT, the prefix is normally drawn from a reference trace. Here the student samples its own trace, so training visits states it can actually reach at inference, including prefixes containing mistakes.

At each token position, both models score the next token using the **same generated continuation prefix**. A teacher may additionally see privileged context. One forward pass over the whole teacher prompt and sampled continuation yields the logits for all of those positions. Causal masking prevents a position from reading later output tokens. This scoring pass is often called teacher prefill or teacher forcing.

## The shared objective

Let `x` be the prompt, `y` the sampled completion and `y[:t]` its prefix before the token at position `t`.

- Student distribution `p(v) = P_student(v | x, y[:t])`.
- Teacher distribution `q(v) = P_teacher(v | teacher_context, y[:t])`.
- Full-vocabulary reverse KL is `sum_v p(v) * (log p(v) - log q(v))`.
- Symmetric Jensen–Shannon divergence uses `m = (p + q) / 2` and `(KL(p || m) + KL(q || m)) / 2`.

The implementation averages the per-position divergence across examples and positions. All traces have fixed length two. The sampled token IDs and teacher logits are held constant for each update. Backpropagation differentiates the student distribution on visited prefixes. For reverse KL, that local gradient has the score-function form with a token advantage of `log q(v) - log p(v)` when maximizing the corresponding objective. Using only the sampled action yields a noisier estimate at a fixed prefix. Optimizing the distribution over entire trajectories would additionally require accounting for how earlier actions change which later prefixes are visited.

For example, consider a sampled prefix after which the student puts probabilities `[0.70, 0.30]` on two tokens and the teacher puts `[0.20, 0.80]`. The observed action might have been the first token. Logit-level distillation still gets supervision about both choices. Reverse KL here is about 0.583 nats.

## OPD · On-policy distillation

1. Train or obtain a teacher and freeze its weights.
2. Generate a fresh completion from the student.
3. Score the same prefixes with both models using the original prompt.
4. Update the student toward the teacher’s distributions.

This repo uses a joint teacher trained with additional supervised updates and full-vocabulary reverse KL. GKD frames the broader design space around rollout sources and divergence choices. Thinking Machines Lab’s implementation applies a sampled-token log-ratio and policy-gradient update.

Sources · [Agarwal et al., GKD, ICLR 2024](https://arxiv.org/abs/2306.13649) · [Thinking Machines Lab, On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)

## OPSD · On-policy self-distillation

1. Generate from the question-only student.
2. Show the same model the verified solution as privileged context.
3. Score the student’s sampled prefixes under both contexts.
4. Stop gradients through the solution-conditioned branch and update the question-only branch.

The teacher changes with the student because they share weights. We use symmetric JSD, a special case of the paper’s generalized JSD objective. The labelled reference is fixed for a prompt and is available before the rollout.

Source · [Zhao et al., Self-Distilled Reasoner, §3.2](https://arxiv.org/html/2601.18734v2#S3.SS2)

## SDPO · Self-distillation policy optimization

1. Generate a fresh student attempt.
2. Run the verifier on that attempt and encode the first failing position plus its expected token, or a pass marker.
3. Give that feedback to a slowly moving self-teacher and score the original sampled prefixes.
4. Minimize reverse KL and update the teacher with `ema = 0.99 * ema + 0.01 * student`.

The verifier builds this diagnostic from the student's actual attempt. The toy diagnostic includes a local correction drawn from the arithmetic verifier. The paper also studies successful sibling rollouts as feedback, a trust-region teacher and symmetric JSD for stability. This implementation takes the full-vocabulary reverse-KL route in Equation 1 and the EMA option. It uses one attempt per prompt for distillation.

Source · [Hübotter et al., Reinforcement Learning via Self-Distillation, §2](https://arxiv.org/html/2601.20802#S2)

## MOPD · Multi-teacher on-policy distillation

1. Start the student and both specialists from a shared warm-up.
2. Independently RL-train one specialist on modular addition and the other on modular multiplication.
3. Route each new student rollout to one frozen specialist by its domain label.
4. Minimize the reverse KL over the specialist’s next-token distributions on the shared prefixes.

The toy experts use eight same-prompt rollouts, a scalar correctness reward with partial credit, and a leave-one-out mean baseline. The distillation stage evaluates all vocabulary entries. The paper also implements sampled-token policy gradients with clipped advantages and a teacher top-k objective with a mass correction. These are different estimators and approximations around the same teacher-routing scheme.

Sources · [Ma et al., MOPD, §3](https://arxiv.org/abs/2606.30406) · [Open-MOPD implementation and capability-imbalance analysis](https://bytedtsinghua-sia.github.io/Open-MOPD/)

## A rollout through all four methods

Take `ADD 3 8 4`. The correct trace is `[0, 4]` since `(3 + 8) mod 11 = 0` and `(0 + 4) mod 11 = 4`. Suppose the student samples `[1, 5]`.

| Method | What the teacher sees when scoring the second token |
| --- | --- |
| OPD | Frozen joint model sees `ADD 3 8 4 ANSWER 1` |
| OPSD | Current model sees `ADD 3 8 4 REFERENCE 0 4 ANSWER 1` |
| SDPO | EMA model sees `ADD 3 8 4 FEEDBACK FIRST 0 ANSWER 1` |
| MOPD | Addition specialist sees `ADD 3 8 4 ANSWER 1` |

The student sees `ADD 3 8 4 ANSWER 1` in every row. The token `5` has yet to be read at this scoring position. Each teacher produces a distribution over what could come next.

## What to measure

Compare held-out exact match and final-token accuracy, and disaggregate by domain. Compare each student with its own initialization. A teacher can be stronger overall and still be weak on out-of-distribution student prefixes. For OPSD and SDPO, test whether the teacher’s added context actually raises accuracy, then perturb the reference or feedback and check how much signal survives.

The initial benchmark matches student-update counts and batch sizes. It uses different extra information and teacher preparation budgets by design. It measures the behavior of a 20-token synthetic language on one split, with no LLM-scale efficiency or accuracy claim. A follow-up scaling experiment should report time to target quality, all generated tokens (including expert RL), teacher-scoring cost and results across seeds.

Writing inspiration · [Caleb Writes Code, Reinforcement Learning is hard..](https://www.youtube.com/watch?v=0SVpmARc90o)
