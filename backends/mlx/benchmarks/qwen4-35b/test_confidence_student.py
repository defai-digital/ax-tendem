import unittest

import numpy as np
from confidence_student import replay, shuffled_margins
from direct_features import EOS


class ConfidenceReplayTests(unittest.TestCase):
    def test_copy_precedes_margin_and_terminal_is_never_accepted(self):
        seq = [
            (5, 5, 3, 0),
            (6, None, 6, 2),
            (next(iter(EOS)), None, next(iter(EOS)), 1.5),
        ]
        row = replay([(5, seq)], 1.5)
        self.assertEqual(
            (row["rounds"], row["proposed"], row["accepted"], row["feature_proposed"]),
            (2, 2, 1, 1),
        )

    def test_equal_threshold_and_last_slot(self):
        seq = [(3, None, 3, 1.5), (4, None, 0, 0), (2, None, 2, 10)]
        self.assertEqual(replay([(4, seq)], 1.5)["proposed"], 1)
        self.assertEqual(replay([(4, seq)], 1.6)["proposed"], 0)

    def test_shuffle_keeps_per_request_eligible_margin_multiset(self):
        trace = [
            (0, None, 0, 1.0),
            (1, None, 2, 2.0),
            (2, 3, 4, 4.0),
            (3, None, 2, 8.0),
        ]
        [(cap, rows)] = shuffled_margins([(5, trace)], np.random.default_rng(4))
        self.assertEqual(cap, 5)
        self.assertEqual(rows[2:], trace[2:])
        self.assertEqual(sorted(r[3] for r in rows[:2]), [1, 2])
        self.assertEqual([r[:3] for r in rows], [r[:3] for r in trace])
