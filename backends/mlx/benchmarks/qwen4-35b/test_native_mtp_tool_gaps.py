import unittest

from native_mtp_tool_gaps import schedule, walk


class TestMatchedSchedules(unittest.TestCase):
    def test_missing_eos_label_cannot_earn_a_hit(self):
        # The verified direct stream omits its terminal token.
        visits = list(walk([0, 3, 9], [0, 3, None], 64))
        self.assertEqual(visits, [(0, True, True), (2, True, False)])
        self.assertEqual(schedule(visits), (2, 2, 1))

    def test_last_capped_pair_is_not_proposed(self):
        visits = list(walk([4, 2], [0, 2], 3))
        self.assertEqual(visits, [(0, True, False), (1, False, False)])

    def test_routes_visit_their_own_offsets(self):
        gold = [1, 2, 3, 4, None]
        native = list(walk([None, 2, 3, 4, 0], gold, 64))
        mtp = list(walk([1, 2, 3, 4, 0], gold, 64))
        self.assertEqual([v[0] for v in native], [0, 1, 3])
        self.assertEqual([v[0] for v in mtp], [0, 2, 4])
