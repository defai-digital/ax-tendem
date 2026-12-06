import unittest

import torch
from native_residual_feature import screen, subset
from native_tool_gaps import region


class ResidualTests(unittest.TestCase):
    def test_replay_charges_abstentions_rejections_and_skips_accepted_position(self):
        base = [(6, [(None, 0), (None, 8), (None, 3), (7, 7), (None, None)])]
        neural = [
            (
                6,
                [
                    (0, None, 0, 64),
                    (8, None, 9, 100),
                    (3, None, 4, 63),
                    (7, None, 4, 99),
                    (248046, None, 5, 100),
                ],
            )
        ]
        result = screen(base, neural, 64, [30, 27, 18])
        self.assertEqual(
            [result[k] for k in ("rounds", "calls", "extra", "extra_hit")], [3, 2, 1, 1]
        )
        self.assertAlmostEqual(result["modeled_ms"], 78.8)
        baseline = screen(base, neural, None, [30, 27, 18])
        self.assertEqual(baseline["calls"], 0)
        self.assertEqual(baseline["rounds"], 4)
        bad = [(6, [(11, None, 0, 64), *neural[0][1][1:]])]
        with self.assertRaisesRegex(ValueError, "teacher label"):
            screen(base, bad, None, [30, 27, 18])

    def test_training_mask_respects_cap_and_preserves_terminal_examples(self):
        schedules = [(4, [(None, 1), (0, 7), (None, 3)]), (8, [(None, None)])]
        data = {"gold": torch.tensor([1, 7, 3, 248044]), "x": torch.arange(4)[:, None]}
        residual = subset(data, schedules)
        self.assertEqual(residual["gold"].tolist(), [1, 248044])
        self.assertEqual(residual["x"].flatten().tolist(), [0, 3])

    def test_reject_shifted_training_labels_and_charge_wrong_neural_candidate(self):
        with self.assertRaisesRegex(ValueError, "training row labels"):
            subset(
                {"gold": torch.tensor([4, 3]), "x": torch.zeros(2, 1)},
                [(5, [(None, 3), (None, 4)])],
            )
        base = [(3, [(None, 1), (None, 7)])]
        predictions = [(3, [(1, None, 0, 64), (7, None, 7, 100)])]
        result = screen(base, predictions, 64, [30, 27, 18])
        self.assertEqual(
            (result["calls"], result["rejected"], result["empty"]), (1, 1, 1)
        )
        self.assertAlmostEqual(result["modeled_ms"], 45.4)

    def test_neural_terminal_nomination_abstains_and_still_charges_call(self):
        for stop in (248044, 248046):
            got = screen(
                [(6, [(None, None)])],
                [(6, [(stop, None, stop, 100)])],
                64,
                [30, 27, 18],
            )
            self.assertEqual(
                (got["calls"], got["extra"], got["empty"], got["rejected"]),
                (1, 0, 1, 0),
            )
            self.assertAlmostEqual(got["modeled_ms"], 18.4)

    def test_gap_regions_are_classified_before_next_token(self):
        head = "<tool_call>\n<function=f>\n"
        self.assertEqual(region("Hello"), "outside")
        self.assertEqual(region("<tool_call>\n<function=f"), "function_header")
        self.assertEqual(region(head + "<parameter=k"), "parameter_header")
        self.assertEqual(region(head + "<parameter=k>\n5"), "parameter_value")
        self.assertEqual(
            region(head + "<parameter=k>\n5\n</parameter>"), "call_framing"
        )
        self.assertEqual(region(head + "</function>\n</tool_call>"), "outside")
