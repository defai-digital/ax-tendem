import unittest

from native_anchor_gate import (
    Step,
    baseline_tail,
    check_ids,
    evaluate,
    fit_allowlist,
    train_table,
    trajectories,
)
from native_anchor_live import predicted_counts


class NativeAnchorTests(unittest.TestCase):
    def test_reverse_cost_matches_forward_replay_from_every_position(self):
        costs = (30.5, 27, 18)
        path = [
            Step(1, 0, 0, None),
            Step(0, None, 9, 9),
            Step(9, 3, 2, None),
            Step(2, None, 7, 7),
            Step(7, 0, None, None),
        ]
        for cap in (5, 6, 7):
            tail = baseline_tail(cap, path, costs)
            for i in range(len(path)):
                measured = evaluate([(cap - i, path[i:])], {}, "disabled", set(), costs)
                self.assertAlmostEqual(tail[i], measured["modeled_ms"])

    def test_support_counts_requests_and_a_vote_can_nominate_zero(self):
        many = [Step(5, None, 0, 0)] * 20
        single = [Step(5, None, 1, 0)]
        rows = [(25, many), (5, single)]
        self.assertNotIn(5, train_table(rows))
        self.assertNotIn(5, fit_allowlist(rows, None, (10, 11, 10))["3"])
        self.assertEqual(train_table(rows + [(5, many[:1])]), {5: 0})
        self.assertEqual(train_table([(5, [Step(0, None, None, None)])]), {})

    def test_unseen_anchor_stop_and_cap_have_distinct_costs(self):
        steps = [(5, [(None, None), (None, 1), (None, 2), (None, 3)])]
        neural = [
            (
                5,
                [
                    (248046, None, 248044, 1000),
                    (1, None, 1, 1000),
                    (2, None, 9, 31),
                    (3, None, 3, 1000),
                ],
            )
        ]
        rows = trajectories({"output_ids": [[0, 4, 1, 2, 3]]}, steps, neural)
        got = evaluate(rows, None, "3", {0, 1}, [30, 27, 18])
        self.assertEqual((got["lookups"], got["calls"], got["extra"]), (3, 2, 0))
        self.assertAlmostEqual(got["modeled_ms"], 72.83)

    def test_ids_cannot_overlap_or_repeat(self):
        seen = set()
        check_ids(["a", "b"], seen)
        for part in (["b"], ["c", "c"]):
            with self.assertRaisesRegex(ValueError, "duplicate"):
                check_ids(part, seen)
        self.assertEqual(seen, {"a", "b"})

    def test_extra_table_obeys_schema_precedence_and_output_cap(self):
        req = {"token_ids": [60, 61], "max_new_tokens": 8}
        ids = [10, 11, 12, 40, 0, 21, 22]
        result = predicted_counts(req, ids, {}, [[10, 11, 12, 40, 0]], {40: 77})
        self.assertEqual(result["extra_hit"], 1)
        req = dict(req, max_new_tokens=2)
        self.assertEqual(predicted_counts(req, [40, 0], {}, [], {40: 0})["proposed"], 0)
