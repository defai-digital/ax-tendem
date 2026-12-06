import itertools
import unittest

from native_tool_replication import coverage
from suffix_cuda_traces import completion


class NativeToolReplicationTests(unittest.TestCase):
    def test_oracle_round_bound_matches_exhaustive_schedules(self):
        # All nonterminal edges of this length can be independently available.
        def rounds(edges, pos):
            if pos > len(edges):
                return 0
            if pos < len(edges) and edges[pos]:
                return 1 + min(rounds(edges, pos + 1), rounds(edges, pos + 2))
            return 1 + rounds(edges, pos + 1)

        for n in range(1, 7):
            for edges in itertools.product((False, True), repeat=n):
                rows = [
                    ((j,), j + 1 if hit else None, j + 1) for j, hit in enumerate(edges)
                ]
                rows.append(((n,), None, None))
                report = coverage([(n + 3, rows)], {})

                self.assertEqual(report["minimum_rounds"], rounds(edges, 0))
                self.assertEqual(report["eligible_positions"], n)

    def test_coverage_excludes_terminal_and_last_budget_slot(self):
        rows = [((1,), 2, 2), ((2,), None, 3), ((3,), None, 4)]
        report = coverage([(4, rows)], {(1,): 2, (2,): 3, (3,): 4})
        self.assertEqual(report["coverage"], {"both": 1, "table_only": 1})
        self.assertEqual(report["minimum_rounds"], 2)

    def test_cuda_terminal_matches_reported_stop(self):
        def row(ids, why):
            return {
                "token_ids": ids,
                "meta": {"completion_tokens": len(ids), "finish_reason": why},
            }

        self.assertEqual(
            completion(row([30, 248046], {"type": "stop", "matched": 248046}), 4), [30]
        )
        self.assertEqual(
            completion(row([30, 40], {"type": "length", "length": 2}), 2), [30, 40]
        )
        for ids, reason in [
            ([248046], {"type": "length", "length": 1}),
            ([248046], {"type": "stop", "matched": 248044}),
            ([30], {"type": "length", "length": 3}),
        ]:
            with self.assertRaises(ValueError):
                completion(row(ids, reason), len(ids))
