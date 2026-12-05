import unittest

from cascade_fit import replay
from direct_features import EOS


class CascadeReplayTests(unittest.TestCase):
    def test_copy_precedes_table_and_table_precedes_feature(self):
        rows = [
            (2, 2, 7, (3,)),
            (9, None, None, (4,)),
            (0, None, 7, (5,)),
            (9, None, None, (4,)),
            (1, None, 1, (6,)),
        ]
        result = replay([(6, rows)], {(3,): 4, (5,): 0})
        self.assertEqual(result["rounds"], 3)
        self.assertEqual(result["proposed"], 2)
        self.assertEqual(result["accepted"], 2)
        self.assertEqual(result["table_proposed"], 1)
        self.assertEqual(result["feature_calls"], 0)

    def test_terminal_and_abstention(self):
        rows = [(4, None, None, (2,)), (EOS[0], None, EOS[0], (7,))]
        result = replay([(5, rows)], {})
        self.assertEqual(
            (result["proposed"], result["accepted"], result["feature_calls"]), (1, 0, 2)
        )
