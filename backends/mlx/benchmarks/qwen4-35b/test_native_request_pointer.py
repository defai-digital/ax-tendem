import unittest

import torch
from direct_features import EOS
from native_request_pointer import Pointer, candidate_pool, saving_mask


class RequestPointerTests(unittest.TestCase):
    def test_sorted_zero_deduplication_membership_and_excluded_specials(self):
        ids, roles = candidate_pool([9, 0, 9, 8, EOS[0]], [2, 9], [[2, 8, 7]], {8})
        self.assertEqual(ids, [0, 2, 7, 9])
        self.assertEqual(
            roles,
            [
                [True, False, False],
                [False, True, True],
                [False, False, True],
                [True, True, False],
            ],
        )

    def test_padded_keys_never_compete_with_class_zero(self):
        model = Pointer()
        with torch.no_grad():
            for param in model.parameters():
                param.zero_()
        logits = model(
            torch.zeros(2, 256),
            torch.ones(2, 2, 128),
            torch.zeros(2, 2, 3),
            torch.tensor([[True, False], [False, False]]),
        )
        self.assertEqual(
            logits.tolist(),
            [[0.0, 0.0, -float("inf")], [0.0, -float("inf"), -float("inf")]],
        )
        self.assertTrue(logits.softmax(1).isfinite().all())

    def test_matched_residuals_start_identical_and_differentiate_at_verified_anchor(
        self,
    ):
        torch.manual_seed(7)
        control = Pointer(residual="hidden")
        torch.manual_seed(7)
        interaction = Pointer(residual="interaction")
        q = torch.cat((torch.ones(1, 128), torch.zeros(1, 128)), dim=1)
        inputs = (
            q,
            torch.ones(1, 1, 128),
            torch.zeros(1, 1, 3),
            torch.ones(1, 1, dtype=torch.bool),
        )
        self.assertTrue(torch.equal(control(*inputs), interaction(*inputs)))
        self.assertEqual(sum(v.numel() for v in control.parameters()), 33284)
        self.assertEqual(sum(v.numel() for v in interaction.parameters()), 33284)
        for model in (control, interaction):
            model(*inputs)[0, 1].backward()
        self.assertTrue(torch.all(control.scale.grad > 0))
        self.assertEqual(interaction.scale.grad.count_nonzero().item(), 0)

    def test_empty_candidate_panel_replays_singleton_abstention(self):
        from direct_features import WIDTH
        from native_request_pointer import Panel, predictions, project

        panel = Panel(
            state=torch.zeros(1, WIDTH * 2),
            gold=torch.tensor([0]),
            base=[(4, [(None, 0)])],
            ids=torch.empty((1, 0), dtype=torch.long),
            roles=torch.empty(1, 0, 3),
            request_index=torch.tensor([0]),
            labels=torch.tensor([0]),
            eligible=torch.tensor([True]),
        )
        features = project(panel, torch.zeros(WIDTH * 2, 128), None)
        self.assertEqual(
            predictions(Pointer(), features, True),
            [(4, [(0, None, EOS[0], 1.0)])],
        )

    def test_oracle_requires_candidate_and_keeps_cheap_policy_available(self):
        from types import SimpleNamespace

        from native_request_pointer_holdout import savings_bounds

        data = SimpleNamespace(
            base=[(4, [(None, 0), (None, None)])],
            ids=torch.tensor([[0, -1]]),
        )
        pred = [(4, [(0, None, 9, 1.0), (EOS[0], None, EOS[0], 1.0)])]
        got = savings_bounds(data, pred, {7}, (1.5, 2, 1), 2)
        self.assertEqual(
            got,
            {
                "pointer_top1": 0,
                "request": 25,
                "fixed": 0,
                "union": 25,
                "unrestricted": 25,
            },
        )

    def test_saving_mask_accounts_for_accepted_successor_cap_and_eos(self):
        # At position zero the cheap policy would accept at one then skip two.
        # Accepting now instead lands on the expensive rejection at two.
        base = [
            (9, [(None, 0), (8, 8), (7, 4), (None, 3), (None, None)]),
            (2, [(None, 0)]),
        ]
        self.assertEqual(
            saving_mask(base, [31.0, 26.0, 18.0]).tolist(),
            [False, False, False, True, False, False],
        )

    def test_batched_mxfp8_rows_keep_their_own_group_scales(self):
        import numpy as np
        from native_embedding_parity import decode

        words = np.full((2, 512), 0xB8383800, dtype="<u4")
        scales = np.full((2, 64), 127, dtype=np.uint8)
        scales[1] = 128
        features = decode(words, scales)
        self.assertEqual(features[:, :4].tolist(), [[0, 1, 1, -1], [0, 2, 2, -2]])
        self.assertTrue(np.array_equal(features[1], decode(words[1], scales[1])))
        with self.assertRaises(ValueError):
            decode(words.astype(np.float32), scales)

    def test_direct_feature_capture_recognizes_both_engine_output_schemas(self):
        from direct_features import validate_direct_rows

        validate_direct_rows([{"mtp": None}, {"stats": None}], 2)
        for batch in (
            [],
            [{}],
            [{"stats": {}}],
            [{"mtp": None, "stats": {"accepted": 1}}],
        ):
            with self.subTest(batch=batch), self.assertRaises(ValueError):
                validate_direct_rows(batch, 1)

    def test_saving_labels_match_independent_forward_replay(self):
        from itertools import product

        from native_request_pointer import CALL_MS

        costs = [31, 26, 18]
        cap = 6

        def remaining(path, pos):
            total = 0
            while pos < len(path):
                token, gold = path[pos]
                if token is None or pos + 2 >= cap:
                    total += costs[2]
                    pos += 1
                elif token == gold:
                    total += costs[0]
                    pos += 2
                else:
                    total += costs[1]
                    pos += 1
            return total

        # Exhaust short trajectories with abstentions, correct and incorrect cheap proposals.
        for choices in product((None, 0, 3), repeat=4):
            path = [(token, 0) for token in choices] + [(None, None)]

            expected = [
                token is None
                and gold is not None
                and i + 2 < cap
                and costs[0] + CALL_MS + remaining(path, i + 2) < remaining(path, i)
                for i, (token, gold) in enumerate(path)
            ]
            self.assertEqual(saving_mask([(cap, path)], costs).tolist(), expected)
