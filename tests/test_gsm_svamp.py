"""Independent numerical checks for the GSM8K trainer's real update paths."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.distributions import Categorical, kl_divergence

from gsm_svamp import SYMBOLS, Row, Trial, number, phase
from smollm2 import SmolLM2


class ObjectiveTests(unittest.TestCase):
    def setUp(self):
        self.device = patch("gsm_svamp.DEVICE", torch.device("cpu"))
        self.device.start()
        self.addCleanup(self.device.stop)
        self.w = torch.nn.Parameter(
            torch.tensor([-0.45, 0.62, 0.08], dtype=torch.float64)
        )
        self.start = self.w.detach().clone()
        self.trial = object.__new__(Trial)
        self.trial.params = {"weight": self.w}
        self.trial.vocab = torch.arange(3)
        self.trial.ids = [0, 1, 2]
        self.trial.batch = lambda rows: rows
        self.traces = [[0, 1], [1]]
        self.trial.generate = lambda prompts, sample: self.traces
        self.trial.tokenizer = SimpleNamespace(
            encode=lambda *a, **kw: SimpleNamespace(ids=[3])
        )
        self.rows = [Row("a", [5], [5, 7], [0, 1], 1), Row("b", [6], [6, 7], [1], 1)]
        self.teacher = {"weight": torch.tensor([1.1, -0.6, 0.2], dtype=torch.float64)}
        self.other = {"weight": torch.tensor([0.4, 0.3, -0.7], dtype=torch.float64)}
        self.bias = torch.tensor([0.7, -0.2, 0.3], dtype=torch.float64)

        def score(prompts, traces, small):
            n = max(map(len, traces))
            return torch.stack(
                [
                    (self.w + (len(p) - 1) * self.bias).log_softmax(-1).expand(n, -1)
                    for p in prompts
                ]
            )

        self.trial.score = score
        self.trial.indices = lambda traces, full=False: (
            torch.tensor([t + [0] * (max(map(len, traces)) - len(t)) for t in traces]),
            torch.tensor(
                [[i < len(t) for i in range(max(map(len, traces)))] for t in traces]
            ),
        )
        self.grad = []
        self.trial.update = lambda opt, loss: self.grad.append(
            torch.autograd.grad(loss, self.w)[0]
        )

    def test_distillation_gradients(self):
        for method in ("opd", "opd_action_kl", "opd_policy_gradient", "opsd", "sdpo"):
            with self.subTest(method=method):
                x = self.start.clone().requires_grad_()
                p = Categorical(logits=x)
                q = Categorical(logits=self.teacher["weight"])
                if method == "opsd":
                    q = Categorical(logits=x.detach() + self.bias)
                    mixture = Categorical(probs=(p.probs + q.probs) / 2)
                    loss = (kl_divergence(p, mixture) + kl_divergence(q, mixture)) / 2
                elif method == "sdpo":
                    q = Categorical(logits=self.other["weight"] + self.bias)
                    loss = kl_divergence(p, q)
                elif method == "opd_policy_gradient":
                    a = torch.tensor([0, 1, 1])
                    logp = p.log_prob(a)
                    loss = -(logp * (q.log_prob(a) - logp).detach()).mean()
                else:
                    loss = kl_divergence(p, q)
                (expected,) = torch.autograd.grad(loss, x)
                ema = {k: v.clone() for k, v in self.other.items()}
                self.trial.distill(self.rows, None, method, self.teacher, ema)
                torch.testing.assert_close(self.grad[-1], expected)
                torch.testing.assert_close(self.w, self.start)
                if method == "sdpo":
                    torch.testing.assert_close(
                        ema["weight"], 0.99 * self.other["weight"] + 0.01 * self.start
                    )

    def test_reward_gradients_and_grpo_clipping(self):
        self.trial.generate = lambda p, s: [[0], [1], [2], [2]]
        self.trial.decode = lambda t: str(t[0])
        row = Row("a", [1], [1], [0], 0)
        for method in ("reinforce", "rloo", "grpo"):
            self.grad.clear()
            rewards = torch.tensor([1.0, 0, 0, 0], dtype=torch.float64)
            adv = rewards
            if method == "rloo":
                adv = rewards - (rewards.sum() - rewards) / 3
            if method == "grpo":
                adv = (rewards - rewards.mean()) / (rewards.std() + 1e-4)
            x = self.start.clone().requires_grad_()
            actions = torch.tensor([0, 1, 2, 2])
            logp = Categorical(logits=x).log_prob(actions)
            (expected,) = torch.autograd.grad(-(logp * adv).mean(), x)

            def capture(opt, loss, method=method):
                self.grad.append(torch.autograd.grad(loss, self.w)[0])
                if method == "grpo" and len(self.grad) == 1:
                    with torch.no_grad():
                        self.w.add_(torch.tensor([4.0, -4.0, -4.0]))

            self.trial.update = capture
            self.trial.reward_step([row], None, method)
            torch.testing.assert_close(self.grad[0], expected, atol=1e-6, rtol=1e-6)
            if method == "grpo":
                torch.testing.assert_close(self.grad[1], torch.zeros_like(self.w))

    def test_numeric_parser(self):
        self.assertEqual(number("1,200.50"), number("1200.500"))
        self.assertEqual(number("-.5"), number("-0.5"))
        for bad in ("", ".", "1.2.3", "1-2", "NaN"):
            self.assertIsNone(number(bad))


class BudgetTests(unittest.TestCase):
    def test_step_crossing_deadline_is_rolled_back(self):
        weight = torch.nn.Parameter(torch.tensor(1.0))
        trial = SimpleNamespace(params={"weight": weight}, tokens=0, examples=0)
        attempted = []

        def update(optimizer):
            optimizer.zero_grad()
            weight.square().backward()
            optimizer.step()
            attempted.append(weight.detach().clone())

        # Start, enter step 1, finish step 1, enter step 2, finish late, report.
        with patch("gsm_svamp.DEVICE", torch.device("cpu")), patch(
            "gsm_svamp.time.perf_counter", side_effect=[0, 0, 1, 1, 3, 3]
        ):
            result = phase(trial, 2, update)
        self.assertEqual(len(attempted), 2)
        self.assertEqual(result["updates"], 1)
        self.assertEqual(result["actual"], 3)
        torch.testing.assert_close(weight, attempted[0])
        self.assertFalse(torch.equal(weight, attempted[1]))


class DecodeTests(unittest.TestCase):
    def test_cache_matches_uncached_greedy_variable_length(self):
        with patch("gsm_svamp.DEVICE", torch.device("cpu")):
            torch.manual_seed(13)
            cfg = {
                "hidden_size": 32,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "num_hidden_layers": 2,
                "intermediate_size": 64,
                "vocab_size": 32,
                "rms_norm_eps": 1e-5,
                "rope_theta": 100000,
            }
            model = SmolLM2(cfg).eval()
            t = object.__new__(Trial)
            t.model = model
            t.ids = list(range(len(SYMBOLS)))
            t.vocab = torch.tensor(t.ids)
            prompts = [[19], [22, 21, 27], [17, 16]]
            result = t.generate(prompts, False)
            for p, trace in zip(prompts, result):
                for i, action in enumerate(trace):
                    token_ids = torch.tensor([p + trace[:i]])
                    with torch.no_grad():
                        logits = model(
                            token_ids, torch.tensor([[len(p) + i - 1]]), t.vocab
                        )
                    self.assertEqual(action, int(logits.argmax()))
