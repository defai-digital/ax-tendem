import unittest

from native_tool_chain import candidates, measure


class ChainTests(unittest.TestCase):
    def test_guess_uses_the_hypothetical_first_even_if_incorrect(self):
        table = {(4, 6): 0, (4, 8): 10}
        self.assertEqual(candidates((4,), 6, {}, table), (6, 0))
        steps = [(5, [((4,), 6, 8), ((4, 8), None, 0), ((8, 0), None, None)])]
        stats = measure(steps, table, 1)
        self.assertEqual((stats["first_miss"], stats["second_hit"]), (1, 0))

    def test_one_slot_does_not_displace_final_target_decision(self):
        table = {(3,): 0, (0,): 4}
        steps = [((3,), None, 0), ((3, 0), None, 4), ((0, 4), None, None)]
        short = measure([(3, steps[:2])], table, 1)
        self.assertEqual(
            (short["proposed"], short["accepted"], short["second"]), (1, 1, 0)
        )
        long = measure([(4, steps)], table, 1)
        self.assertEqual(
            (long["proposed"], long["accepted"], long["rounds"]), (2, 2, 1)
        )

    def test_wrong_second_returns_to_corrected_history(self):
        table = {(2,): 3, (2, 3): 9, (1,): 8, (1, 8): 5}
        steps = [
            ((2,), None, 3),
            ((2, 3), None, 1),
            ((1,), None, 8),
            ((1, 8), None, 5),
            ((8, 5), None, None),
        ]
        counts = measure([(8, steps)], table, 1)
        self.assertEqual(
            (counts["rounds"], counts["accepted"], counts["second_hit"]), (2, 3, 1)
        )
