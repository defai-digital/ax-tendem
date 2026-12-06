"""Check that both training seeds qualify before choosing a deployment checkpoint."""

import unittest
from copy import deepcopy

from contrastive_transfer import select
from discriminant_rank import FISHER


class TransferTest(unittest.TestCase):
    def test_selector_requires_each_seed_and_each_panel(self):
        rows = {"chat": {"top1": 8, "top16": 10}}
        validation = {"parent": rows, "results": {}}
        parent = {
            "sha256": FISHER,
            "ratio": 1.0,
            "margin": 16,
            "grid": {"chat": {"16": 100}, "code": {"16": 100}},
        }
        calibration = {"parent": parent}
        for seed in (7351, 7352):
            validation["results"][str(seed)] = {
                "metrics": {k: deepcopy(rows) for k in ("tail", "full")}
            }
            for mode, ratio in (("tail", 0.97), ("full", 0.98)):
                calibration[f"{mode}-{seed}"] = {
                    "ratio": ratio,
                    "margin": 64,
                    "grid": {"chat": {"64": 99}, "code": {"64": 98}},
                }
        self.assertEqual(select(calibration, validation), "tail")
        calibration["tail-7352"]["grid"]["code"]["64"] = 102
        self.assertEqual(select(calibration, validation), "full")
        validation["results"]["7351"]["metrics"]["full"]["chat"]["top16"] = 9
        with self.assertRaisesRegex(ValueError, "no full-vocabulary"):
            select(calibration, validation)
