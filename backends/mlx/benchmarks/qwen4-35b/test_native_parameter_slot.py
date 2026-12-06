from collections import Counter
import unittest

from native_parameter_slot import binding, candidates, fit, predict


class PositionTests(unittest.TestCase):
    def test_require_verified_complete_function_and_parameter(self):
        fields = {"search": ["to", "from"], "search_more": ["num"]}
        text = "<tool_call>\n<function=search"
        self.assertIsNone(binding(text, fields))
        body = text + ">\n"
        self.assertEqual(binding(body + "<parameter=from>", fields)[1], [])
        self.assertEqual(
            binding(body + "<parameter=from>\n", fields)[1:], ([1], ["to"], None)
        )
        suffix = "<parameter=from>\nvalue\n</parameter>\n<para"
        self.assertEqual(binding(body + suffix, fields)[1:], ([1], ["to"], "<para"))
        self.assertIsNone(binding(body + "</function>\n", fields))
        self.assertIsNone(binding(body + "<tool_call>\n<function=search_m", fields))
        self.assertEqual(
            binding(body + "<tool_call>\n<function=search_more>\n", fields)[0],
            "search_more",
        )

    def test_group_token_zero_and_keep_unavailable_mass(self):
        votes = Counter({0: 5, 1: 2, 2: 3})
        for unavailable in ({}, {2: None}):
            choices = {0: 0, 1: 0, **unavailable}
            self.assertEqual(predict("60", choices, votes, 10), 0)
            self.assertIsNone(predict("80", choices, votes, 10))
        self.assertIsNone(predict("60", {0: 7}, Counter({0: 1}), 1))
        self.assertIsNone(predict("unanimous", {0: 0, 1: None}, votes, 10))

    def test_same_text_different_token_boundary_vetoes(self):
        state = ("find", [], ["a", "ab"], "<parameter=a")
        variants = {
            ("find", "a"): {"<parameter=a": [([10, 3], 7)]},
            ("find", "ab"): {"<parameter=a": [([11, 3], 8)]},
        }
        choices = candidates(state, [9, 10, 3], variants)
        self.assertEqual(choices, {0: 7, 1: None})

    def test_training_counts_each_request_once_and_keeps_earlier_valid_labels(self):
        class Identity:
            def decode(self, ids, **kwargs):
                return ids

        tools = [
            {
                "function": {
                    "name": "f",
                    "parameters": {"properties": {"a": {}, "b": {}}},
                }
            }
        ]
        call = "<tool_call>\n<function=f>\n<parameter=b>\nX\n</parameter>\n<parameter=unknown>\n"
        votes, support = fit([(tools, call * 3, Identity())])
        self.assertEqual(support, [1, 0])
        self.assertEqual(votes[0], {1: 1})
