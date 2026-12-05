import copy
import unittest
from itertools import pairwise

import torch
from direct_features import EOS
from recurrent_state_audit import compare
from recurrent_student import History
from recurrent_transfer_quality import grade, stable_badges
from student_miss_audit import released_copy


class RecurrentStudentTests(unittest.TestCase):
    def test_history_is_causal_and_resets_between_requests(self):
        with torch.random.fork_rng():
            torch.manual_seed(13)
            model = History()
            torch.nn.init.normal_(model.readout.weight)
            x = torch.randn(2, 5, 128)
        carried = model(x, True)
        cleared = model(x, False)
        torch.testing.assert_close(carried[:, 0], cleared[:, 0])
        self.assertFalse(torch.allclose(carried[:, 1:], cleared[:, 1:]))
        torch.testing.assert_close(model(x[:, :3], True), carried[:, :3])
        torch.testing.assert_close(model(x[1:], True), carried[1:])
        changed = x.clone()
        changed[:, 0] += 3
        torch.testing.assert_close(model(changed, False)[:, 1:], cleared[:, 1:])

    def test_partial_rejection_and_accepted_draft_state(self):
        req = {"token_ids": [9], "max_new_tokens": 5}
        ids = [1, 2, 3, 4, 5]
        rows = []
        for i, (anchor, gold) in enumerate(pairwise(ids)):
            rows.append(
                {
                    "anchor": anchor,
                    "gold": gold,
                    "best": 0 if i == 2 else gold,
                    "copy": released_copy([9] + ids[: i + 1]),
                    "state": str(i) * 64,
                    "logits": str(9 - i) * 64,
                }
            )
        live = {
            "token_ids": ids,
            "stats": {"proposed": 2, "rounds": 3, "accepted": 1, "copied": 0},
            "trace": [
                {
                    "anchor": 1,
                    "state": rows[0]["state"],
                    "logits": rows[0]["logits"],
                    "proposal": 2,
                },
                {
                    "anchor": 2,
                    "state": rows[1]["state"],
                    "logits": None,
                    "proposal": None,
                },
                {
                    "anchor": 3,
                    "state": rows[2]["state"],
                    "logits": rows[2]["logits"],
                    "proposal": 0,
                },
            ],
        }
        direct = {"first": 1, "anchors": rows}
        result = compare(req, direct, live)
        self.assertEqual(result["accepted_state_checks"], 1)
        self.assertEqual(result["student_miss"], 1)
        missing = copy.deepcopy(direct)
        missing["anchors"][2]["logits"] = None
        blank = copy.deepcopy(live)
        blank["trace"][2]["logits"] = None
        with self.assertRaisesRegex(ValueError, "missing singleton"):
            compare(req, missing, blank)
        for key in ("state", "logits", "proposal"):
            wrong = copy.deepcopy(live)
            wrong["trace"][2][key] = None
            with self.assertRaises(ValueError):
                compare(req, direct, wrong)

    def test_terminal_and_one_token(self):
        for gold, first in (([], EOS[0]), ([2], 2)):
            report = {
                "token_ids": gold,
                "trace": [],
                "stats": dict.fromkeys(["accepted", "proposed", "copied", "rounds"], 0),
            }
            self.assertEqual(
                compare(
                    {"token_ids": [9], "max_new_tokens": 1},
                    {"first": first, "anchors": []},
                    report,
                )["state_checks"],
                0,
            )

    def test_behavior_and_format_are_scored_separately(self):
        import inspect

        code = inspect.getsource(stable_badges)
        case = {"function": "stable_badges", "cases": [[[["a", "a", "b"]], [1, 1, 2]]]}
        raw = grade(code, case)
        fenced = grade("```python\n" + code.strip() + "\n```", case)
        self.assertTrue(raw["raw_function"])
        self.assertFalse(fenced["raw_function"])
        self.assertEqual(fenced["examples"], [True])
        self.assertFalse(grade("```python\ndef stable_badges(", case)["reviewed"])
