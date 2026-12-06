import unittest

from native_tool_scale_fit import oracle_cost, with_anchors


class ScaleTests(unittest.TestCase):
    def test_deployed_precedence_and_token_zero(self):
        base = [(5, [(0, 0), (None, 3172), (None, 13)])]
        self.assertEqual(
            with_anchors(base, [[40, 40, 0]])[0][1], [(0, 0), (3172, 3172), (None, 13)]
        )

    def test_oracle_preserves_base_skips_and_rejects_stop_or_low_margin(self):
        base = [(8, [(None, 0), (None, 3), (8, 1), (None, 9), (None, None)])]
        seq = [
            (
                8,
                [
                    (0, None, 0, 32),
                    (3, None, 3, 100),
                    (1, None, 1, 100),
                    (9, None, 9, 31),
                    (248046, None, 248046, 50),
                ],
            )
        ]
        # Skipping the first correct nomination lets the next hit skip the costly base rejection.
        self.assertAlmostEqual(
            oracle_cost(base, seq, [30, 27, 18]), 18 + 30.4 + 18 + 18
        )
        self.assertGreater(
            oracle_cost([(2, [(None, 0)])], [(2, [(0, None, 0, 50)])], [1, 5, 4]), 1
        )
        with self.assertRaisesRegex(ValueError, "label"):
            oracle_cost([(5, [(None, 0)])], [(5, [(2, None, 0, 50)])], [30, 27, 18])
