import unittest

import torch
from discriminant_copy import with_mask
from discriminant_rank import select_rank
from discriminant_student import (
    balanced_weights,
    count_by_group,
    discriminant,
    subspaces,
)
from trained_head_schedule import route


class DiscriminantTests(unittest.TestCase):
    def test_deployed_schedule_includes_bonus_history_and_terminal_singleton(self):
        req = {"token_ids": [3, 0, 7], "max_new_tokens": 5}
        steps, counts = route(req, [3, 0, 7, 248046], [-1, -1, 248046], 234)
        self.assertEqual(steps, [(0, 0, True, True), (2, 3, True, False)])
        self.assertEqual(
            counts, {"rounds": 2, "copied": 2, "proposed": 2, "accepted": 1}
        )
        steps, _ = route({"token_ids": [], "max_new_tokens": 3}, [5, 0, 8], [0, 8], 0)
        self.assertEqual(steps, [(0, 0, False, True)])
        steps, _ = route({"token_ids": [], "max_new_tokens": 2}, [7, 8], [8], 0)
        self.assertEqual(steps, [(0, -1, False, False)])

    def test_rank_screen_checks_both_controls_and_each_panel(self):
        def panels(times, added=0.05):
            return {
                key: {"16": {"scaled": cost, "added_anchor": added}}
                for key, cost in zip(("chat", "code", "mixed"), times, strict=True)
            }

        grid = {
            "standalone128": panels([100, 100, 100]),
            "nested128": panels([98, 98, 98]),
            "nested64": panels([97.5, 97.5, 97.5]),
            "nested256": panels([90, 90, 101]),
            "nested512": panels([90, 90, 90], 0.025),
        }
        self.assertIsNone(select_rank(grid)[1])
        grid["nested64"] = panels([96, 96, 96])
        self.assertEqual(select_rank(grid)[1], "nested64")

    def test_weights_balance_sources_even_when_their_row_counts_differ(self):
        weights = balanced_weights(12, 3)
        self.assertAlmostEqual(weights[:12].sum().item(), 7.5)
        self.assertAlmostEqual(weights[12:].sum().item(), 7.5)

    def test_absent_class_has_a_finite_prior_and_no_context_direction(self):
        x = torch.tensor([[-2.0, 1.0], [-1.0, 0.0], [1.0, 1.0], [2.0, 0.0], [0.0, 2.0]])
        labels = torch.tensor(
            [0, 0, 1, 1, 3]
        )  # 3 is the pooled out-of-vocabulary type.
        head, priors = discriminant(x, labels, torch.ones(len(x)), 3)
        self.assertEqual(head["rows"].shape, (3, 2))
        self.assertTrue(torch.isfinite(priors).all())
        self.assertTrue(torch.equal(head["rows"][2], torch.zeros(2)))
        scores = (x @ head["rows"].float().T) + head["bias"]
        self.assertEqual(scores[:4].argmax(1).tolist(), labels[:4].tolist())

    def test_translation_preserves_class_decisions_in_uncentered_runtime(self):
        x = torch.tensor(
            [[-2.0, 0.0], [-1.0, 1.0], [1.0, 0.0], [2.0, -1.0], [0.0, 2.0]]
        )
        labels = torch.tensor([0, 0, 1, 1, 2])

        def decisions(data):
            h, _ = discriminant(data, labels, torch.ones(len(x)), 2)
            return (data @ h["rows"].float().T + h["bias"]).argmax(1)

        self.assertTrue(
            torch.equal(decisions(x)[:4], decisions(x + torch.tensor([13.0, -6.0]))[:4])
        )

    def test_within_request_hits_and_a_false_copy_change_visited_positions(self):
        seq = [
            (5, None, 5, 1.5),
            (22, None, 22, 5.0),
            (22, None, 0, 4.0),
            (9, 4, 9, 2.0),
        ]
        got = count_by_group([(6, seq)], 1.5, {5}, {5, 22})
        self.assertEqual(got["existing"]["accepted"], 1)
        self.assertEqual(
            got["added"],
            {"eligible": 1, "proposed": 1, "accepted": 0, "proposed_added_id": 0},
        )
        self.assertEqual(got["absent"]["eligible"], 0)

    def test_copy_mask_checks_released_policy_and_preserves_zero_token(self):
        trace = [(4, [(2, 2, 7, 1.0), (0, 0, 8, 0.5)])]
        tags = [[(2, 1), (0, 7)]]
        self.assertEqual(with_mask(trace, tags, 234), trace)
        got = with_mask(trace, tags, 128)[0][1]
        self.assertEqual([row[1] for row in got], [None, 0])
        with self.assertRaisesRegex(ValueError, "disagrees"):
            with_mask(trace, [[(2, 0), (0, 7)]], 234)

    def test_subspaces_serialize_with_deployed_shape_and_repeatable_seed(self):
        gen = torch.Generator().manual_seed(17)
        x = torch.randn(128, 24, generator=gen)
        labels = torch.randint(0, 21, (128,), generator=gen)
        a = subspaces(x, labels, torch.ones(128), 20, 3)
        b = subspaces(x, labels, torch.ones(128), 20, 3)
        for name in ("fisher", "pca"):
            self.assertEqual(a[name].shape, (24, 3))
            self.assertEqual(a[name].dtype, torch.bfloat16)
            self.assertTrue(torch.equal(a[name], b[name]))
