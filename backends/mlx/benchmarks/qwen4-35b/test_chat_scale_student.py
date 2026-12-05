import unittest
from collections import Counter
from unittest.mock import patch

import numpy as np
import torch
from chat_scale_exposure import exposure_bin
from chat_scale_live import compare_replay
from chat_scale_student import (
    VALIDATION,
    calibrate,
    dataset,
    diagnose,
    wider_vocabulary,
)
from direct_features import EOS, ROW
from native_pair import process_memory


class ChatScaleTests(unittest.TestCase):
    def test_distinct_request_count_uses_predicted_successors(self):
        # A repeated token earns one vote per request. The first emitted token
        # conditions the next prediction, and terminal labels cannot extend the shortlist.
        sequences = [[123, 0, 0, EOS[0]], [123, 0, 2, 2]]
        groups = []
        for sequence in sequences:
            g = np.zeros(len(sequence), dtype=ROW)
            g["token"] = sequence
            groups.append(g)
        requests = [{"token_ids": [1], "max_new_tokens": 4} for _ in sequences]
        with patch("chat_scale_student.read", return_value=groups):
            data = dataset([(None, "train", requests)])
        self.assertEqual(data["df"], Counter({0: 2, 2: 1}))
        self.assertEqual(data["gold"].tolist(), [0, 0, EOS[0], 0, 2, 2])
        self.assertEqual(wider_vocabulary([17], data["df"]), [0, 17])
        self.assertEqual(wider_vocabulary([17], {2: 2, 1: 2, 3: 1}, limit=2), [1, 17])

    def test_calibration_ignores_test_performance(self):
        def panel(a, b):
            return {
                k: {"target_ms": t, "drafted": 0} for k, t in [("1.5", a), ("2.0", b)]
            }

        metrics = {name: panel(100, 95) for name in VALIDATION}
        metrics["chat-test"] = panel(1, 10000)
        self.assertEqual(calibrate(metrics, metrics)["margin"], 2.0)

    def test_oracle_respects_copy_priority_and_terminal_budget(self):
        seq = [(0, None, 0, 1), (9, 3, 9, 2), (12, None, 3, 0), (EOS[0], None, 0, 2)]
        out = diagnose([(5, seq)], torch.tensor([0, 9]))
        self.assertEqual(
            (out["eligible_nonterminal_no_copy"], out["covered"], out["correct_top1"]),
            (2, 1, 1),
        )
        self.assertEqual(out["oracle"]["accepted"], 1)
        self.assertEqual(out["correct_below_margin_1_5"], 1)

    def test_exposure_bins_include_zero_and_boundary_counts(self):
        self.assertEqual(
            [exposure_bin(n) for n in (0, 1, 2, 4, 5, 15, 16, 100)],
            ["0", "1", "2-4", "2-4", "5-15", "5-15", "16+", "16+"],
        )

    def test_process_memory_rejects_missing_or_duplicate_measurements(self):
        text = "  20 maximum resident set size\n  30 peak memory footprint\n"
        self.assertEqual(
            process_memory(text), {"peak_rss_bytes": 20, "peak_footprint_bytes": 30}
        )
        for invalid in ("", text + text, text.replace("30", "0")):
            with self.assertRaises(ValueError):
                process_memory(invalid)

    def test_compare_replay_keeps_request_level_discrepancies(self):
        a = {"rounds": 4, "proposed": 2, "accepted": 1}
        b = {**a, "rounds": 5}
        result = compare_replay([a, b], [{"stats": b}, {"stats": a}])
        self.assertEqual(result["matched"], 0)
        self.assertEqual(
            [r["live_minus_offline"]["rounds"] for r in result["differences"]], [1, -1]
        )


class DeploymentManifestTests(unittest.TestCase):
    def test_content_address_roundtrip_and_invalid_margin(self):
        import hashlib
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from trained_feature_manifest import export

        with TemporaryDirectory() as tmp:
            bundle = Path(tmp)
            (bundle / "token_fit.safetensors").write_bytes(b"encoder")
            (bundle / "readout.safetensors").write_bytes(b"readout")
            (bundle / "ids.json").write_bytes(b"[0,1]")

            def hash_of(name):
                return hashlib.sha256((bundle / name).read_bytes()).hexdigest()

            (bundle / "student.json").write_text(
                json.dumps({"weights": {"token_fit": hash_of("token_fit.safetensors")}})
            )
            (bundle / "readout.json").write_text(
                json.dumps(
                    {
                        "weights": hash_of("readout.safetensors"),
                        "ids": hash_of("ids.json"),
                    }
                )
            )
            manifest = export(bundle, 1.5)
            self.assertEqual(manifest.stem, hash_of(manifest.name))
            self.assertEqual(export(bundle, 1.5), manifest)
            self.assertNotIn("copy_mask", json.loads(manifest.read_bytes()))
            for mask in (0, 128, 234, 255):
                configured = export(bundle, 1.5, mask)
                self.assertNotEqual(manifest, configured)
                self.assertEqual(json.loads(configured.read_bytes())["copy_mask"], mask)
            for invalid in (True, -1, 256, 1.5):
                with self.assertRaisesRegex(ValueError, "copy mask"):
                    export(bundle, 1.5, invalid)
            self.assertNotEqual(export(bundle, 2), manifest)
            for invalid in (-1, 1e39, float("nan"), float("inf")):
                with self.assertRaises(ValueError):
                    export(bundle, invalid)
            (bundle / "ids.json").write_bytes(b"[0,2]")
            with self.assertRaisesRegex(ValueError, "disagree"):
                export(bundle, 1.5)
