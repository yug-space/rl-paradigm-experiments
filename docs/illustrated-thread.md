# On-policy distillation from scratch

1/ I built on-policy distillation from scratch to see what actually changes between OPD, OPSD, SDPO and MOPD.

One tiny Transformer. Four algorithms. One git commit per method so you can follow exactly where the training signal comes from.

2/ The idea that made it click for me: let the student generate first.

Then ask the teacher what it would predict after each prefix the student actually wrote, including its mistakes. Both models score those same prefixes.

3/ OPD · On-policy distillation

The student generates a trace. A frozen teacher scores the next token after each prefix the student wrote. Both see the same question and prefix. The student learns from the teacher’s distribution using reverse KL.

![OPD uses a frozen external teacher. The teacher and student score the same sampled prefix and the student updates with reverse KL.](diagrams/opd.png)

[Edit the OPD diagram](diagrams/opd.excalidraw)

4/ OPSD · On-policy self-distillation

Run the same model twice. The student sees the question. The teacher also sees a verified solution. Compare both predictions on each student prefix with Jensen–Shannon divergence and update through the student branch.

![OPSD uses the same model in two roles. The teacher sees a verified solution and the student updates with Jensen–Shannon divergence.](diagrams/opsd.png)

[Edit the OPSD diagram](diagrams/opsd.excalidraw)

5/ SDPO · Self-distillation policy optimization

The student attempts the task. A verifier flags its first mistake. A moving-average copy of the student reads that feedback and scores the original prefixes. Train the student on those distributions.

![SDPO runs the attempt through a verifier. The EMA self-teacher reads the diagnosis and scores the original prefix.](diagrams/sdpo.png)

[Edit the SDPO diagram](diagrams/sdpo.excalidraw)

6/ MOPD · Multi-teacher on-policy distillation

I RL-train one expert per domain. Addition rollouts go to the frozen addition expert. Multiplication rollouts go to the multiplication expert. Each expert scores the same prefixes the student wrote.

![MOPD routes the addition rollout to the frozen addition expert, then updates the student with reverse KL.](diagrams/mopd.png)

[Edit the MOPD diagram](diagrams/mopd.excalidraw)

7/ The part I underestimated: the teacher can teach the student about tokens it never sampled.

If the student puts 30% on a candidate and the teacher puts 80% on it, full-vocabulary distillation still uses that signal. One rollout gives you an entire distribution at each step.

8/ Toy results, 3 CPU seeds, 534 held-out prompts. Exact match: SFT 93.6%, OPD 83.6%, OPSD 44.3%, SDPO 30.3%, MOPD 71.3%. SFT won. OPSD swung from 7.3% to 83.0% across seeds. I wanted to see those failures too.

9/ The repo walks through SFT → OPD → OPSD → SDPO → MOPD, one commit at a time. It includes the CPU experiment, research notes and four editable Excalidraw diagrams. The useful diff is what the teacher sees.
