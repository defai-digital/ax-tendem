import unittest

from stable.analyze_stage_clock import reconcile


class TestStageClock(unittest.TestCase):
    def test_tile_override_only_changes_eight_rows_in_nearest_config_lookup(self):
        from stable.verify_moe_tiles import width_eight_override

        old = {m: {"block": m} for m in (1, 2, 4, 8, 16, 24, 32)}
        new = width_eight_override(old)
        for n in range(1, 65):
            before = old[min(old, key=lambda k: abs(k - n))]
            after = new[min(new, key=lambda k: abs(k - n))]
            self.assertEqual(after, old[4] if n == 8 else before)

    def test_experts_are_deduplicated_within_each_layer_across_rows(self):
        import numpy as np
        from stable.analyze_expert_routes import prefix_expert_counts

        ids = np.broadcast_to(np.arange(8, dtype=np.uint8), (8, 40, 8)).copy()
        ids[4:, 7, :] += 8
        self.assertEqual(prefix_expert_counts(ids), [320] * 4 + [328] * 4)
        ids[1, 0, 1] = ids[1, 0, 0]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            prefix_expert_counts(ids)

    def test_match_key_includes_prefix_and_first_four_target_inputs(self):
        output = list(range(64))

        def event(anchor, width):
            return {
                "draft": list(range(anchor, anchor + width)),
                "accepted": 3,
                "bonus": anchor + 4,
                "ms": [0, 1, 0, 2, 0],
                "rid": "p",
            }

        events = [event(i, 4) for i in range(0, 64, 4)]
        response = {
            "rid": "p",
            "output": output,
            "rounds": 16,
            "histogram": [0, 0, 0, 16],
        }
        short = reconcile(response, events + [event(64, 4)], 4)
        long = []
        for e in events:
            # The first three proposals are accepted at both widths. Width eight
            # exposes a fourth that mismatches the target, followed by unused IDs.
            long.append(dict(e, draft=[*e["draft"], 91, 92, 93, 94]))
        self.assertEqual(short.keys(), reconcile(response, long, 8).keys())
        long[0]["draft"][3] = 77
        with self.assertRaisesRegex(ValueError, "reproduce"):
            reconcile(response, long, 8)
        events[-1]["ms"][3] = float("nan")
        with self.assertRaisesRegex(ValueError, "stage time"):
            reconcile(response, events, 4)
