import unittest
from unittest.mock import patch

import numpy as np
import torch
from direct_features import ROW
from history_pointer import HIT, MISS, SINGLE, Pointer, candidates, collect, replay


class HistoryPointerTests(unittest.TestCase):
    def test_future_tokens_only_change_labels(self):
        req = {"token_ids": [77, 79], "max_new_tokens": 5}
        sources = [(None, None, [req])]
        model = Pointer(True).eval()
        keys = torch.randn(128, 128)
        encoder = torch.ones(4096, 128)
        head = {
            "rows": torch.zeros(2, 128, dtype=torch.bfloat16),
            "bias": torch.zeros(2),
        }
        cases = []
        for successor in (77, 62):
            rows = np.zeros(3, dtype=ROW)
            rows["token"] = [40, successor, 12]
            rows["hidden"][1:] = successor
            with patch("history_pointer.read", return_value=[rows]):
                data = collect(sources, encoder, head, torch.tensor([0, 1]))
            cases.append(data)
        left, right = cases
        self.assertGreater(left["labels"][0].item(), 0)
        self.assertEqual(right["labels"][0].item(), 0)
        for k in ("query", "attrs", "options"):
            self.assertTrue(torch.equal(left[k][0], right[k][0]))
        self.assertTrue(torch.equal(model(left, [0], keys), model(right, [0], keys)))

    def test_history_window_and_order(self):
        pool, _ = candidates(
            [99] + [0] * 128 + list(range(1, 18)) + [11, 248045], 1, {0, 14}
        )
        self.assertEqual(pool, [11, 17, 16, 15, 13, 12, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1])

    def test_verifier_rounds_and_lookup_cost(self):
        seq = [
            (12, -1, True, True, 0),
            (31, -1, True, True, 1),
            (51, -1, True, True, 2),
            (42, -1, True, True, -1),
            (75, -1, False, False, -1),
        ]
        result = replay({"requests": [seq]}, [(12, 0.9), (31, 0.9), (85, 0.8)], 0.7)
        self.assertEqual(
            [
                result[k]
                for k in (
                    "rounds",
                    "head_calls",
                    "lookups",
                    "added_proposals",
                    "added_hits",
                )
            ],
            [4, 3, 3, 2, 1],
        )
        self.assertAlmostEqual(result["charged_ms"], HIT + MISS + 2 * SINGLE + 3 * 0.46)
        off = replay({"requests": [seq]}, [], 1)
        self.assertEqual(off["rounds"], 5)
        self.assertEqual(off["lookups"], 0)


if __name__ == "__main__":
    unittest.main()
