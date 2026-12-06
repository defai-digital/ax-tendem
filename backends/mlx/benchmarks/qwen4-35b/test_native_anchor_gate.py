import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from native_anchor_gate import (
    Step,
    baseline_tail,
    check_ids,
    evaluate,
    fit_allowlist,
    train_table,
    trajectories,
)
from native_anchor_gate import run as gate_run
from native_anchor_live import FROZEN_PAIRS, frozen_pairs, predicted_counts
from native_anchor_live import run as live_run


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

    def test_gate_report_cannot_be_overwritten(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "screen.json"
            output.write_text("keep")
            with self.assertRaises(FileExistsError):
                gate_run(*([None] * 6), output)
            self.assertEqual(output.read_text(), "keep")

    def test_live_requires_support_selection_and_publishes_only_valid_output(self):
        report = {
            "selected": {"table": "12"},
            "gates": {"table": {"12": [40, 510]}},
            "table": {"40": 3172, "510": 15704},
        }
        self.assertEqual(frozen_pairs(report), FROZEN_PAIRS)
        for policy in ("disabled", "always"):
            with (
                self.subTest(policy=policy),
                self.assertRaisesRegex(ValueError, "support-selected"),
            ):
                frozen_pairs(dict(report, selected={"table": policy}))

        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "nested" / "timing"
            with (
                patch(
                    "native_anchor_live.measure_and_check",
                    side_effect=ValueError("replay mismatch"),
                ),
                self.assertRaisesRegex(ValueError, "replay mismatch"),
            ):
                live_run(*([None] * 8), output)
            self.assertFalse(output.exists())
            output.mkdir()
            with self.assertRaises(FileExistsError):
                live_run(*([None] * 8), output)

            valid = Path(tmp) / "valid"

            def complete(*args):
                staged = args[-1]
                staged.mkdir()
                (staged / "summary.json").write_text("{}")

            with patch("native_anchor_live.measure_and_check", side_effect=complete):
                live_run(*([None] * 8), valid)
            self.assertEqual((valid / "summary.json").read_text(), "{}")

    def test_first_complete_publisher_wins_and_failed_serialization_can_retry(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier

        from native_anchor_gate import publish_report

        with TemporaryDirectory() as root:
            output = Path(root) / "screen.json"
            with self.assertRaises(ValueError):
                publish_report(output, {"cost": float("nan")})
            self.assertFalse(output.exists())
            barrier = Barrier(2)

            def publish(i):
                barrier.wait()
                try:
                    publish_report(output, {"winner": i})
                    return i
                except FileExistsError:
                    return None

            with ThreadPoolExecutor(2) as pool:
                wins = [i for i in pool.map(publish, (0, 1)) if i is not None]
            self.assertEqual(len(wins), 1)
            self.assertEqual(json.loads(output.read_bytes()), {"winner": wins[0]})
            self.assertEqual(list(output.parent.iterdir()), [output])
