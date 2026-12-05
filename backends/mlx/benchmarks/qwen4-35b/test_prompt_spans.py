import unittest

from compact_pair import validate
from direct_features import EOS
from prompt_span_confirmation import check_fixtures
from prompt_spans import candidates, check_branches, replay


class PromptSpanTests(unittest.TestCase):
    def test_empty_branch_audit_fails(self):
        with self.assertRaises(ValueError):
            check_branches([])

    def test_fresh_edits_change_observable_behavior(self):
        check_fixtures()

    def test_matching_does_not_extend_past_prompt(self):
        self.assertEqual(candidates([1, 2, 3], [4, 1, 2], 2), [3])
        self.assertEqual(candidates([3, 4], [3, 4, 8, 4], 2), [])
        self.assertEqual(candidates([2, 3, 2, 9], [2], 2), [])

    def test_partial_rejection_does_not_commit_second_token(self):
        request = {"token_ids": [1, 2, 3], "max_new_tokens": 8}
        self.assertEqual(replay(request, [1, 2, 9], 2), (2, 2, 1))
        self.assertEqual(replay(request, [1, 7], 2), (2, 2, 0))
        self.assertEqual(replay(request, [1, 2, 3], 2), (1, 2, 2))
        for eos in EOS:
            self.assertEqual(
                replay({**request, "token_ids": [1, 2, eos]}, [1, 2], 2), (1, 2, 1)
            )
            self.assertEqual(
                replay({**request, "token_ids": [1, eos, 2]}, [1], 2), (1, 2, 0)
            )

    def test_cap_reserves_last_output(self):
        for cap, result in (
            (1, (0, 0, 0)),
            (2, (1, 0, 0)),
            (3, (1, 1, 1)),
            (4, (1, 2, 2)),
        ):
            request = {"token_ids": [1, 2, 3, 4], "max_new_tokens": cap}
            self.assertEqual(replay(request, [1, 2, 3, 4][:cap], 2), result)

    def test_multi_proposal_limit_is_explicit(self):
        stats = {
            "rounds": 1,
            "accepted": 2,
            "proposed": 2,
            "draft_us": 1,
            "verify_us": 1,
            "rejection_us": 0,
        }
        row = {"stats": stats, "token_ids": [1, 2, 3], "elapsed_ns": 1}
        with self.assertRaises(ValueError):
            validate(row, "span", 4)
        validate(row, "span", 4, proposal_width=2)
        stats["proposed"] = 3
        with self.assertRaises(ValueError):
            validate(row, "span", 4, proposal_width=2)
