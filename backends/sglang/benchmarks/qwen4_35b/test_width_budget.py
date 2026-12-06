import unittest

import numpy as np
from stable.width_budget import best_threshold, measured_costs, score


class TestWidthBudget(unittest.TestCase):
    def test_retrieval_charges_lost_prefix_and_respects_final_token_cap(self):
        import torch
        from stable.retrieve_first_proposal import nearest
        from stable.retrieve_first_proposal import score as retrieval_score

        rows = (
            torch.eye(3),
            torch.tensor([2, 4, 8]),
            torch.tensor([1, 2, 3]),
            torch.tensor([2, 5, 7]),
            torch.tensor([6, 0, 0]),
            torch.tensor([4, 1, 4]),
        )
        memory = (torch.eye(3), torch.tensor([9, 4, 8]), torch.tensor([1, 2, 4]))
        for packed in (False, True):
            sim, token = nearest(memory, rows, int8=packed)
            result = retrieval_score(rows, token, sim, 0.9)
            self.assertEqual(result["switches"], 2)
            self.assertEqual(result["breaks"], 1)
            self.assertEqual(result["rescues"], 1)
            self.assertEqual(result["credited_extra_tokens"], 0)
            self.assertEqual(result["lost_tokens"], 3)

    def test_cap_preserves_first_four_commits_and_charges_full_draft(self):
        rows = np.array([[-1, 2], [1, 7], [6, 1]])
        stats = score(rows, np.array([True, True, False]), 8.0, 10.0)
        self.assertEqual(stats["retained_commits"], 7)
        self.assertEqual(stats["logged_commits"], 10)
        self.assertAlmostEqual(
            stats["modeled_gain_percent"], 100 * (7 / 26 / (10 / 30) - 1)
        )

        def runs(draft, target):
            return {
                "matched_per_launch": [
                    {"mean_ms": {"draft_forward": draft, "target_forward": target}}
                ]
                * 2
            }

        self.assertEqual(
            measured_costs({"widths": {"4": runs(1, 6), "8": runs(2, 9)}}), (8, 11)
        )
        # Training can choose full verification for every round.
        bad = np.array([[-1, 8], [0, 8]])
        self.assertEqual(best_threshold(bad, bad[:, 0], 8.0, 10.0), -np.inf)
