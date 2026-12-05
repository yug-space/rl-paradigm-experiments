import unittest

import torch

from distill.model import Decoder, score
from distill.objectives import js_divergence, reverse_kl
from distill.task import FEEDBACK, FIRST, NONE, PASS, SECOND, dataset, feedback_prompt, prompt


class DistillationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_student_gradient_and_identical_distributions(self):
        for objective in (reverse_kl, js_divergence):
            student = torch.tensor([[[0.2, 1.4, -1.1]]], requires_grad=True)
            teacher = torch.tensor([[[1.2, -0.4, 0.1]]], requires_grad=True)
            self.assertAlmostEqual(objective(student, student).item(), 0.0, places=7)
            loss = objective(student, teacher)
            self.assertGreater(loss.item(), 0)
            loss.backward()
            self.assertTrue(student.grad.abs().sum() > 0)
            self.assertIsNone(teacher.grad)

    def test_scoring_aligns_shifted_and_privileged_prefixes(self):
        model = Decoder().eval()
        rows, targets, _, _ = dataset("cpu")
        rows, targets = rows[:4], targets[:4]
        privileged = feedback_prompt(rows, targets, torch.zeros_like(targets))
        with torch.no_grad():
            for prefix in (prompt(rows), privileged):
                scored = score(model, prefix, targets)
                first = model(prefix)[:, -1]
                second = model(torch.cat((prefix, targets[:, :1]), dim=1))[:, -1]
                torch.testing.assert_close(scored, torch.stack((first, second), dim=1))

    def test_feedback_identifies_first_mismatch(self):
        rows, _, _, _ = dataset("cpu")
        targets = torch.tensor([[2, 3], [4, 5], [6, 7]])
        attempts = torch.tensor([[1, 4], [4, 1], [6, 7]])
        result = feedback_prompt(rows[:3], targets, attempts)[:, 4:7]
        torch.testing.assert_close(result, torch.tensor([
            [FEEDBACK, FIRST, 2], [FEEDBACK, SECOND, 5], [FEEDBACK, PASS, NONE],
        ]))

    def test_split_is_disjoint_under_operand_swap(self):
        train, _, held_out, _ = dataset("cpu")

        def keys(rows):
            return {(op, min(a, b), max(a, b), c) for op, a, b, c in rows.tolist()}

        self.assertFalse(keys(train) & keys(held_out))
        self.assertEqual(len(train) + len(held_out), 2 * 11**3)

    def test_mopd_routes_each_row_to_its_domain_expert(self):
        from distill.experts import routed_loss
        from distill.task import ADD, MUL

        class ConstantDecoder(torch.nn.Module):
            def __init__(self, logits):
                super().__init__()
                self.logits = torch.nn.Parameter(torch.tensor(logits))

            def forward(self, tokens):
                return self.logits.expand(*tokens.shape, -1)

        student = ConstantDecoder([2.0, 0.0, 0.0])
        add = ConstantDecoder([2.0, 0.0, 0.0])
        multiply = ConstantDecoder([0.0, 2.0, 0.0])
        rows = torch.tensor([[MUL, 2, 3, 4], [ADD, 2, 3, 4], [MUL, 3, 4, 5]])
        completion = torch.zeros((3, 2), dtype=torch.long)
        expected = 2 / 3 * reverse_kl(student.logits, multiply.logits)
        loss = routed_loss(student, {ADD: add, MUL: multiply}, rows, prompt(rows), completion)
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertIsNone(add.logits.grad)
        self.assertIsNone(multiply.logits.grad)
