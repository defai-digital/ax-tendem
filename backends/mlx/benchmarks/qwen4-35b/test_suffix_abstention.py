import unittest
from unittest.mock import Mock

from native_tool_panel import native_requests
from native_tool_request import render
from suffix_abstention import boundary_requests, check
from toolcall_panel import MARKER


class SuffixAbstentionTests(unittest.TestCase):
    def test_budget_filter_counts_prompt_and_completion(self):
        items = [
            {"system": MARKER + ' [{"name":"f"}]', "conversations": [{"value": "test"}]}
        ]
        cases = [{"id": 0}]
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = list(range(1920))
        self.assertEqual(native_requests(cases, items, tokenizer, cap=128), ([], [0]))
        rows, skipped = native_requests(
            cases, items, tokenizer, cap=128, context_limit=2048
        )
        self.assertEqual(len(rows[0]["request"]["token_ids"]), 1920)
        self.assertEqual(skipped, [])
        tokenizer.apply_chat_template.return_value = list(range(1921))
        self.assertEqual(
            native_requests(cases, items, tokenizer, cap=128, context_limit=2048),
            ([], [0]),
        )
        for limit in (127, 2049, False):
            with self.assertRaises(ValueError):
                native_requests(cases, items, tokenizer, cap=128, context_limit=limit)

    def test_buffered_renderer_matches_the_selected_text_build(self):
        tokenizer = Mock()
        args = (tokenizer, [{"role": "user", "content": "hello"}], [], 128)
        tokenizer.apply_chat_template.return_value = [1] * 1920
        self.assertEqual(len(render(*args, context_limit=2048)["token_ids"]), 1920)
        with self.assertRaises(ValueError):
            render(*args)
        tokenizer.apply_chat_template.return_value = [1] * 1921
        with self.assertRaises(ValueError):
            render(*args, context_limit=2048)
        for token in (-1, 248053, 248054, 248056, 248057, 248077, True):
            tokenizer.apply_chat_template.return_value = [0, token]
            with self.assertRaises(ValueError):
                render(*args)

    def test_schema_candidate_ids_match_buffered_engine_bounds(self):
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = [248044, 198]
        tools = [{"type": "function", "function": {"name": "lookup"}}]
        for token in (248044, 248046, 248057, 248077, -1, True):
            tokenizer.encode.return_value = [token]
            with self.assertRaisesRegex(ValueError, "invalid candidate ID"):
                render(tokenizer, [{"role": "user", "content": "hi"}], tools, 1)
        tokenizer.encode.return_value = [0, 248076]
        req = render(tokenizer, [{"role": "user", "content": "hi"}], tools, 1)
        self.assertEqual(req["schema_fragments"], [[0, 248076]])

    def test_replay_counts_zero_candidate_and_final_correction_slot(self):
        ids = [1, 0, 2]
        table = {(1,): 0}
        req = {"token_ids": [9], "max_new_tokens": 3}
        stats = {"rounds": 1, "accepted": 1, "proposed": 1, "copied": 0}
        check({"stats": stats, "token_ids": ids}, req, ids, table)
        with self.assertRaises(ValueError):
            check({"stats": dict(stats, proposed=0), "token_ids": ids}, req, ids, table)
        req["max_new_tokens"] = 2
        check(
            {"stats": dict(stats, accepted=0, proposed=0), "token_ids": ids[:2]},
            req,
            ids[:2],
            table,
        )

    def test_caps_preserve_verified_prefix_after_rejection_and_abstention(self):
        ids = list(range(1, 20))
        req = {"request": {"token_ids": [31], "max_new_tokens": 20}, "id": "case"}
        tests, transitions = boundary_requests(
            [req], [{"token_ids": ids}], {(3,): 4, (6,): 0}
        )
        self.assertEqual(
            set(transitions),
            {
                "empty-then-hit",
                "empty-then-reject",
                "reject-then-empty",
                "empty-then-empty",
            },
        )
        chosen = {r["max_new_tokens"] for r, _ in tests}
        for _, pos in transitions.values():
            self.assertTrue({pos + 2, pos + 3} <= chosen)
        self.assertTrue(all(ref == ids[: r["max_new_tokens"]] for r, ref in tests))
