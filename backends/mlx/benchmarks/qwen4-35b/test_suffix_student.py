import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from native_pair import write
from suffix_student import compile_table, fit, lookup, prefixes, prepare, replay
from suffix_student_live import crosscheck


def example(tokens, cap=8):
    return {"token_ids": [90], "max_new_tokens": cap}, tokens


class SuffixStudentTests(unittest.TestCase):
    def test_per_request_votes_ties_and_eos(self):
        votes = fit(
            [
                example([1, 2, 1, 2, 1, 2]),
                example([1, 4, 1, 5]),
                example([1]),
                example([1, 2]),
            ]
        )
        self.assertEqual(votes[(1,)], {2: 2, None: 2})
        self.assertNotIn((1,), compile_table(votes, 2, 75))
        self.assertEqual(
            compile_table(fit([example([1, 2])] * 3 + [example([1])]), 2, 75)[(1,)], 2
        )
        self.assertNotIn(
            (1,),
            compile_table(fit([example([1, 2])] * 2 + [example([1, 4])] * 2), 2, 75),
        )

    def test_verified_prefix_and_terminal_boundaries(self):
        self.assertEqual(list(prefixes(*example([2, 3], 2))), [((90, 2), 3)])
        self.assertEqual(
            list(prefixes(*example([2, 3], 3))), [((90, 2), 3), ((90, 2, 3), None)]
        )
        self.assertEqual(list(prefixes(*example([], 1))), [])
        for ids in ([248044], [True], [248077]):
            with self.assertRaises(ValueError):
                list(prefixes(*example(ids)))
        self.assertEqual(lookup((3, 2, 1), {(1,): 4, (2, 1): 5}), 5)
        self.assertIsNone(lookup((), {(1,): 4}))

    def test_precedence_tracks_selected_source_and_preserves_fallback(self):
        table = {(1,): 3, (2, 1): 4}
        tests = [
            ((2, 1), 5, 4, {(2, 1): 4}, 0, 1),
            ((1,), 5, 5, {(2, 1): 4}, 1, 0),
            ((1,), None, 3, {(2, 1): 4}, 0, 1),
            ((1,), 3, 3, table, 0, 1),
            ((7,), 6, 6, table, 1, 0),
        ]
        for hist, copy, gold, preferred, copies, table_hits in tests:
            with self.subTest(hist=hist, copy=copy, preferred=preferred):
                r = replay([(4, [(hist, copy, gold)])], table, preferred=preferred)
                self.assertEqual(
                    (r["accepted"], r["copied"], r["table_hit"]),
                    (1, copies, table_hits),
                )
        r = replay([(2, [((1,), 3, 3)])], table, preferred=table)
        self.assertEqual((r["accepted"], r["proposed"], r["copied"]), (0, 0, 0))

    def test_copy_precedence_rejection_and_cap(self):
        rows = [(5, [((1,), 2, 2), ((2,), None, 3), ((3,), None, 4), ((4,), None, 5)])]
        result = replay(rows, {(1,): 0, (2,): 9, (3,): 0, (4,): 5})
        self.assertEqual(
            result,
            {
                "rounds": 3,
                "proposed": 2,
                "accepted": 1,
                "copied": 1,
                "table_hit": 0,
                "table_miss": 1,
            },
        )
        no_guess = replay(prepare([example([2], 1), example([2, 3], 2)]), {(2,): 0})
        self.assertEqual(no_guess["proposed"], 0)
        zero = replay(prepare([example([2, 0, 4], 3)]), {(2,): 0})
        self.assertEqual(zero["table_hit"], 1)

    def test_terminal_rejection_counts_and_no_round_after_cap_one(self):
        # The first token is obtained during prefill. A natural stop still needs verification.
        at_cap = replay(prepare([example([2], 1)]), {(2,): 3})
        self.assertEqual((at_cap["rounds"], at_cap["proposed"]), (0, 0))
        terminal = replay(prepare([example([2], 4)]), {(2,): 3})
        self.assertEqual(
            (terminal["rounds"], terminal["proposed"], terminal["table_miss"]),
            (1, 1, 1),
        )

    def test_cpu_cli_produces_a_table_and_preserves_output_on_bad_receipt(self):
        from suffix_student import INDEX

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = root / "train.json"
            valid = root / "validation.json"
            model = root / "model"

            def receipt(path, prompts):
                write(
                    path,
                    {
                        "target_index": INDEX,
                        "requests": [
                            {"token_ids": [i], "max_new_tokens": 3} for i in prompts
                        ],
                        "output_ids": [[2, 3, 4] for _ in prompts],
                    },
                )

            receipt(train, [10, 11])
            receipt(valid, [12])
            args = [
                sys.executable,
                "-S",
                Path(__file__).with_name("suffix_student.py"),
                "train",
                "--train-receipt",
                train,
                "--validation-receipt",
                valid,
                "--output",
                model,
            ]
            subprocess.run(args, check=True, capture_output=True)
            weights = json.loads((model / "suffix.json").read_bytes())
            self.assertIn([[2], 3], weights["entries"])
            self.assertEqual(
                json.loads((model / "fit.json").read_bytes())["validation"][
                    "table_hit"
                ],
                1,
            )
            receipt(valid, [11])
            args[-1] = root / "new"
            failed = subprocess.run(args, capture_output=True, text=True, check=False)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("must be distinct", failed.stderr)
            self.assertFalse(args[-1].exists())

    def test_requires_real_serving_counters(self):
        from compact_mtp import digest

        req, ids = example([2, 3, 4], 3)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            row = {
                "token_ids": ids,
                "stats": {"rounds": 2, "accepted": 0, "proposed": 0, "copied": 0},
            }
            hashes = {}
            for index in (0, 1):
                name = f"{index}-copy.json"
                write(out / name, [row])
                hashes[name] = digest(out / name)
            write(out / "summary.json", {"raw_sha256": hashes})
            cases = [{"request": req, "id": "q", "panel": "code"}]
            crosscheck(out, cases, [row], {"copy": {}})
            with self.assertRaisesRegex(ValueError, "schedule differs"):
                crosscheck(out, cases, [row], {"copy": {(2,): 3}})
