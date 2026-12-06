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
        self.assertAlmostEqual(
            oracle_cost(base, seq, [30, 27, 18], call_ms=0, margin=0), 18 + 30 + 30
        )
        self.assertGreater(
            oracle_cost([(2, [(None, 0)])], [(2, [(0, None, 0, 50)])], [1, 5, 4]), 1
        )
        with self.assertRaisesRegex(ValueError, "label"):
            oracle_cost([(5, [(None, 0)])], [(5, [(2, None, 0, 50)])], [30, 27, 18])


class RankingTests(unittest.TestCase):
    def test_strongest_other_excludes_gold_and_masks_stop_and_absent_labels(self):
        import torch
        from chat_scale_student import ranking_penalty
        from direct_features import EOS

        logits = torch.tensor(
            [[30.0, 29.0, 0.0], [8.0, 4.0, 0.0], [0.0, 1.0, 4.0], [9.0, 4.0, 1.0]],
            requires_grad=True,
        )
        loss = ranking_penalty(
            logits, torch.tensor([0, 1, 2, -1]), torch.tensor([0, 15, EOS[0], 999])
        )
        self.assertEqual(loss.item(), 8.375)
        loss.backward()
        self.assertEqual(
            logits.grad.tolist(),
            [
                [-0.125, 0.125, 0.0],
                [0.125, -0.125, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ],
        )

    def test_control_cost_selection_skips_accepted_successor_and_cap(self):
        from native_folded_cost import control_positions

        self.assertEqual(
            control_positions(5, [(0, 0), (None, 1), (None, 7), (None, 8)]), {2}
        )

    def test_failed_mirrored_timing_can_retry_same_destination(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from native_folded_cost import run

        def fail_after_first_pass(output):
            output.mkdir()
            (output / "pass-0.json").write_text("[]")
            raise ValueError("second pass diverged")

        with TemporaryDirectory() as root:
            dest = Path(root) / "measured"
            with (
                patch("native_folded_cost.measure", side_effect=fail_after_first_pass),
                self.assertRaisesRegex(ValueError, "diverged"),
            ):
                run(dest)
            self.assertFalse(dest.exists())
            dest.mkdir()
            with self.assertRaises(FileExistsError):
                run(dest)

    def test_embedding_cache_uses_frequency_then_token_id(self):
        from native_folded_cost import cache_ids

        self.assertEqual(
            cache_ids({"output_ids": [[7, 0, 5], [7, 5, 1]]}, 3), [5, 7, 0]
        )

    def test_measured_cost_is_charged_even_on_neural_abstention(self):
        from native_residual_feature import screen

        base = [(6, [(None, 7), (0, 0), (None, 4)])]
        preds = [(6, [(7, None, 7, 3), (0, None, 0, 32), (4, None, 4, 32)])]
        recorded = screen(base, preds, 32, [30, 26, 18], call_ms=0.125)
        self.assertEqual(recorded["calls"], 1)
        self.assertEqual(recorded["modeled_ms"], 48.125)

    def test_ranks_follow_serving_ties_and_handle_absent_gold(self):
        import torch
        from native_host_screen import candidate_ranks

        ids = torch.tensor([0, 3, 8])
        scores = torch.tensor([[4, 4, 0], [4, 4, 0], [4, 4, 0], [4, 4, 0]])
        self.assertEqual(
            candidate_ranks(scores, ids, torch.tensor([0, 3, 1, 15])).tolist(),
            [1, 2, 4, 4],
        )
