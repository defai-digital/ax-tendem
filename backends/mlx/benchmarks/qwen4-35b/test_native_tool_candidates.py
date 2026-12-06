import unittest

from native_tool_candidates import fragment_ids, matches, successors
from native_tool_request import render


class NativeToolCandidateTests(unittest.TestCase):
    def test_longest_prefix_consensus_and_terminal(self):
        choices = successors([[1, 2, 3], [1, 2, 4], [2, 8]])
        self.assertEqual(matches([7, 1], choices, 3), (1, 2))
        self.assertEqual(matches([1, 2], choices, 3), (2, None))
        self.assertEqual(matches([9, 2], choices, 3), (1, 8))
        self.assertEqual(matches([1, 2, 3], choices, 3), (3, None))
        self.assertEqual(matches([], choices, 3), (0, None))

    def test_fragment_end_votes_to_abstain(self):
        self.assertEqual(matches([4, 5], successors([[4, 5], [4, 5, 6]]), 3), (2, None))

    def test_ambiguous_longest_prefix_blocks_shorter_usable_prefix(self):
        seq = [[1, 2, 3, 4, 5, 100], [1, 2, 3, 4, 5, 200], [2, 3, 4, 5, 300]]
        self.assertEqual(matches([1, 2, 3, 4, 5], successors(seq), 6), (5, None))
        self.assertEqual(matches([2, 3, 4, 5], successors(seq), 6), (4, 300))

    def test_render_uses_names_from_offered_tools_only(self):
        class Tokenizer:
            def encode(self, text, add_special_tokens):
                return list(text.encode())

            def apply_chat_template(self, messages, **kwargs):
                return list(messages[0]["content"].encode())

        tk = Tokenizer()
        tools = [{"type": "function", "function": {"name": "one", "parameters": None}}]
        request = render(tk, [{"role": "user", "content": "two"}], tools, 8)
        self.assertEqual(
            request["schema_fragments"], [list(b"<tool_call>\n<function=one>\n")]
        )
        self.assertEqual(request["token_ids"], list(b"two"))
        for schema in ([], {"properties": None}):
            with self.assertRaises(TypeError):
                fragment_ids(
                    [
                        {
                            "type": "function",
                            "function": {"name": "one", "parameters": schema},
                        }
                    ],
                    tk,
                )
