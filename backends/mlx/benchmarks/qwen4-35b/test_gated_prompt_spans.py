import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from direct_features import EOS
from gated_prompt_spans import PANEL, SOURCE
from prepare_copy_cli import prepare
from prompt_span_confirmation import check_fixtures
from prompt_spans import candidates, replay
from span_verifier_cost import summarize


class GatedSpanTests(unittest.TestCase):
    def test_first_proposal_survives_threshold(self):
        prompt = [9, 1, 2, 3]
        for history, expected in (
            ([8], []),
            ([1], [2]),
            ([9, 1], [2, 3]),
            ([1, 2], [3]),
        ):
            self.assertEqual(
                candidates(prompt, history, 2, min_double_match=2), expected
            )
        self.assertEqual(candidates(prompt, [1], 2), [2, 3])
        self.assertEqual(candidates([1, 2, 1, 9], [1], 2, min_double_match=2), [])

    def test_gate_handles_cap_and_terminal_tokens(self):
        for cap in (1, 2, 3, 4):
            req = {"token_ids": [8, 1, 2, 3], "max_new_tokens": cap}
            self.assertEqual(
                replay(req, [1, 2, 3, 4][:cap], 2, min_double_match=2),
                ((0, 0, 0), (1, 0, 0), (1, 1, 1), (2, 1, 1))[cap - 1],
            )
        for eos in EOS:
            self.assertEqual(
                replay(
                    {"token_ids": [8, 1, eos, 2], "max_new_tokens": 8},
                    [1],
                    2,
                    min_double_match=2,
                ),
                (1, 1, 0),
            )

    def test_fixture_examples(self):
        check_fixtures(SOURCE, PANEL)

    def test_balanced_costs(self):
        rows = [
            dict(branch=b, arm=a, accepted=min(1, b) if a == 0 else b, ns=1000000)
            for b in range(3)
            for a in (1, 2, 0, 0, 2, 1)
        ]
        result = summarize([rows])
        self.assertTrue(all(v == 1.0 for r in result for v in r["mean_ms"].values()))
        for bad in (
            [],
            [rows[:-1]],
            [rows[:3] + rows[3:6][::-1] + rows[6:]],
            [[dict(rows[0], ns=False), *rows[1:]]],
        ):
            with self.assertRaises(ValueError):
                summarize(bad)

    def test_prepare_refuses_existing_tree_and_unrecognized_base_patch(self):
        with TemporaryDirectory() as t:
            root = Path(t)
            patch = root / "bad.patch"
            patch.write_text("bad")
            with self.assertRaises(FileExistsError):
                prepare(patch, root)
            with self.assertRaises(ValueError):
                prepare(patch, root / "new")
            self.assertEqual(list(root.iterdir()), [patch])
