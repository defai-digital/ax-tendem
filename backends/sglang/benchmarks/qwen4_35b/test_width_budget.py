import unittest

import numpy as np
from stable.width_budget import best_threshold, measured_costs, score


class TestWidthBudget(unittest.TestCase):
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
