# On-policy distillation from scratch

1/ How much does the teacher matter in on-policy distillation? I built OPD, OPSD, SDPO and MOPD from scratch with one tiny Transformer.

OPD took exact match from 36.8% → 83.6% on held-out arithmetic. SDPO fell to 30.3%. One git commit per method.

![One student training loop, with a frozen teacher, solution-conditioned self-teacher, feedback-conditioned teacher, or routed specialist.](distillation-loop.png)

[Edit the diagram](distillation-loop.excalidraw)

2/ Same warm-up per seed. 200 student updates. 534 held-out prompts. SFT led at 93.6%. The wildest result was OPSD: 7.3% on one seed and 83.0% on another. Bars show means. Each dot is one run.

![Mean exact match across three CPU seeds. Warm-up 36.8%, SFT 93.6%, OPD 83.6%, OPSD 44.3%, SDPO 30.3%, MOPD 71.3%. OPSD has the widest seed spread.](diagrams/benchmark.png)

3/ OPD: say the student writes [1, 5] when the correct trace is [0, 4]. The frozen teacher scores token 2 after the wrong prefix [1]. That’s the point of on-policy distillation: train on prefixes the student actually visits. I used reverse KL.

![A frozen external teacher scores the same sampled prefix as the student. The student updates with reverse KL.](diagrams/opd.png)

[Edit the diagram](diagrams/opd.excalidraw)

4/ OPSD: same weights, two prompts. I put the verified trace [0, 4] in the teacher’s prompt. Both passes still predict token 2 after the student’s [1]. I used Jensen–Shannon divergence to compare the two predictions.

![The same model scores the rollout twice. Only the teacher prompt includes the verified solution.](diagrams/opsd.png)

[Edit the diagram](diagrams/opsd.excalidraw)

5/ SDPO: the attempt creates the hint. On [1, 5] the verifier returns “first token should be 0.” An EMA copy of the student reads that feedback and rescores the prefix. The teacher moves toward the student after each update.

![A verifier diagnoses the sampled trace. An exponential moving average of the student scores the original prefix using that feedback.](diagrams/sdpo.png)

[Edit the diagram](diagrams/sdpo.excalidraw)

6/ MOPD: I RL-trained an addition expert and a multiplication expert. An ADD prompt routes the student’s rollout to the frozen addition teacher. The shared student hit 78.9% on addition and 63.8% on multiplication.

![A domain router selects the addition specialist, which grades the same sampled prefix the student saw.](diagrams/mopd.png)

[Edit the diagram](diagrams/mopd.excalidraw)

7/ The part that clicked for me: a token can get supervision even if it was never sampled. If the student gives token 0 a 30% chance and the teacher gives it 80%, the full-vocab loss sees that gap even when the student sampled token 1.

8/ The repo has one commit per method, raw numbers for all three seeds, four editable method diagrams and a write-up of exactly what each teacher sees. The whole experiment runs on CPU.
