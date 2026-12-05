import unittest

import numpy as np
import torch
from direct_features import EOS
from feature_student import token_fit
from student_miss_audit import align, analyze, replay
from student_miss_fit import training_weights


class MissAuditTests(unittest.TestCase):
    def test_actual_eos_and_cap(self):
        req = {"token_ids": [20], "max_new_tokens": 4}
        f = {
            "first": 3,
            "anchors": [
                {
                    "anchor": 3,
                    "gold": EOS[-1],
                    "best": EOS[-1],
                    "rank": 1,
                    "margin": 0,
                    "copy": None,
                }
            ],
        }
        m = {"first": 3, "anchors": [[3, EOS[-1], EOS[-1], 1, 2]]}
        with self.assertRaises(ValueError):
            align(req, [3], f, {"first": 3, "anchors": [[3, EOS[-1], EOS[-1], 1, 1.5]]})
        rows = align(req, [3], f, m)
        self.assertEqual(replay(rows, 4, "feature-copy"), (1, 1, 0))
        self.assertEqual(analyze(rows, 4), {})
        m["anchors"][0][1] = EOS[0] if EOS[0] != EOS[-1] else 4
        with self.assertRaises(ValueError):
            align(req, [3], f, m)
        for cap in (1, 4):
            self.assertEqual(
                align(
                    {**req, "max_new_tokens": cap},
                    [],
                    {"first": EOS[0], "anchors": []},
                    {"first": EOS[0], "anchors": []},
                ),
                [],
            )

    def test_replay_skips_verified_second_anchor(self):
        rows = [
            dict(copy=None, best=4, mtp=5, gold=4, rank=1),
            dict(copy=9, best=2, mtp=9, gold=9, rank=2),
            dict(copy=None, best=3, mtp=7, gold=6, rank=19),
        ]
        self.assertEqual(replay(rows, 4, "feature-copy"), (2, 1, 1))
        self.assertEqual(replay(rows, 4, "copy"), (2, 1, 1))
        self.assertEqual(analyze(rows, 4)[("abstain", "student_only")], 1)

    def test_weights_use_prefix_cap_and_terminal(self):
        groups = [
            {"token": np.array([7, 8, 9, 10, EOS[0]])},
            {"token": np.array([7, 1, 2])},
        ]
        plans = [
            {"token_ids": [7, 8, 99], "max_new_tokens": 6},
            {"token_ids": [44], "max_new_tokens": 3},
        ]
        self.assertEqual(training_weights(groups, plans).tolist(), [1, 1, 2, 1, 2, 1])

    def test_invalid_weights_are_rejected_before_projection(self):
        for w in (
            torch.ones(3),
            torch.tensor([1.0, float("nan")]),
            torch.tensor([1.0, 0.0]),
        ):
            with self.assertRaises(ValueError):
                token_fit(
                    torch.ones(2, 1),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    transition_weights=w,
                )
