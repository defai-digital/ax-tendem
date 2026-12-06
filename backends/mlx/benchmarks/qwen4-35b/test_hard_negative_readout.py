"""Negative-token sampling and trained readout export invariants."""

import unittest

import torch
from hard_negative_readout import TEMPERATURE, fold, losses, negatives


class ReadoutTest(unittest.TestCase):
    def test_tail_excludes_gold_and_exact_hard_set(self):
        scores = torch.arange(30, dtype=torch.float32).repeat(2, 1)
        labels = torch.tensor([29, 0])
        sampled = negatives(scores, labels, "tail", torch.Generator().manual_seed(1))
        self.assertEqual(sampled[0, :8].tolist(), list(range(28, 20, -1)))
        for label, row in zip(labels.tolist(), sampled.tolist(), strict=True):
            self.assertNotIn(label, row)
            self.assertEqual(len(set(row)), 16)

    def test_tail_matches_full_partition_with_constant_tail(self):
        scores = torch.zeros(2, 32)
        scores[:, :8] = torch.arange(9, 1, -1).float()
        x = torch.ones(2, 1)
        delta, offset = torch.zeros(32, 1), torch.zeros(32)
        labels = torch.tensor([25, -1])
        arms = [
            losses(
                scores, labels, x, delta, offset, mode, torch.Generator().manual_seed(8)
            )
            for mode in ("tail", "full")
        ]
        torch.testing.assert_close(*arms)

    def test_fold_preserves_score_at_mean_on_rounded_rows(self):
        rows = torch.tensor([[2.0, -1.0], [-2.0, 0.5]], dtype=torch.bfloat16)
        mean, scale = torch.tensor([10.0, -12.0]), torch.tensor([1.0, 2.0])
        bias, offset = torch.tensor([0.3, -0.1]), torch.tensor([0.05, 0.02])
        delta = torch.tensor([[0.0001, 0.003], [-0.001, 0.0001]])
        actual, intercept = fold(rows, bias, delta, offset, mean, scale)
        self.assertEqual(actual[0, 0], rows[0, 0])
        torch.testing.assert_close(
            actual.float() @ mean + intercept,
            rows.float() @ mean + bias + TEMPERATURE * offset,
        )
