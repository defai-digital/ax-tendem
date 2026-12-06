"""Matching counts do not prove that the runtime proposed the same token."""

import unittest

from discriminant_rank_audit import check_trace, margin_witnesses


class RankTraceTest(unittest.TestCase):
    def test_checks_ordered_rejected_tokens(self):
        req = [{"token_ids": [10], "max_new_tokens": 3}]
        records = "AX_RANK_REQUEST [[10],3]\nAX_RANK_ACTION [0,12,false,false]"
        row = '{"token_ids":[11,13,15]}'
        expected = [[[0, 12, False, False]]]
        self.assertEqual(
            check_trace(row, records, req, [[11, 13, 15]], expected), expected
        )
        with self.assertRaisesRegex(ValueError, "ordered proposal"):
            check_trace(
                row, records.replace(",12,", ",14,"), req, [[11, 13, 15]], expected
            )

    def test_margin_witness_requires_both_fixed_rank_controls(self):
        low = [[[0, 12, False, True], [2, 8, True, False]]]
        high = [[[0, -1, False, False], [1, 2, False, False], [2, 8, True, False]]]
        traces = {
            "nested64": low,
            "nested64-m32": high,
            "nested128-m12": low,
            "nested128": high,
        }
        self.assertEqual(margin_witnesses(traces)["nested64"]["count"], 1)
        traces["nested128"] = low
        with self.assertRaisesRegex(ValueError, "never distinguish"):
            margin_witnesses(traces)
