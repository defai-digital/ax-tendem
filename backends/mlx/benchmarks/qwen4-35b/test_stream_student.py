import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from direct_features import ROW
from stream_capture import STREAM_ROW, pack, stream_tensor
from stream_student import coordinates


class TargetStreamTests(unittest.TestCase):
    def test_packing_round_trip_and_alignment(self):
        with TemporaryDirectory() as tmp:
            raw, reference, packed = [Path(tmp) / n for n in ("raw", "ref", "packed")]
            rows = np.zeros(2, dtype=STREAM_ROW)
            rows["step"] = [0, 1]
            rows["streams"][0, 0, 0] = -0.125
            rows["streams"][1, 3, 2047] = 1024
            rows.tofile(raw)
            original = np.zeros(2, dtype=ROW)
            original["step"] = [0, 1]
            original.tofile(reference)
            receipt = pack(raw, reference, packed)
            np.testing.assert_array_equal(
                stream_tensor(packed, receipt, 2), rows["streams"]
            )
            rows["streams"][0, 0, 0] = 1.000001
            rows.tofile(raw)
            with self.assertRaisesRegex(ValueError, "BF16"):
                pack(raw, reference, packed)
            original["token"][1] = 42
            original.tofile(reference)
            with self.assertRaisesRegex(ValueError, "trajectory"):
                pack(raw, reference, packed)

    def test_equal_streams_match_dense_control_and_order_is_preserved(self):
        gen = torch.Generator().manual_seed(17)
        hidden = torch.randn(2, 2048, generator=gen)
        weights = torch.randn(4, 2048, 32, generator=gen) * 0.01
        data = {
            "parent": torch.zeros(2, 128),
            "mixed": hidden,
            "streams": hidden[:, None, :].repeat(1, 4, 1),
        }
        rows = slice(None)
        baseline = coordinates(data, "streams", weights, rows)
        torch.testing.assert_close(
            baseline, coordinates(data, "mixed", weights, rows), atol=2e-6, rtol=1e-5
        )
        data["streams"][:, 2] = 0
        changed = coordinates(data, "streams", weights, rows)
        torch.testing.assert_close(changed[:, :64], baseline[:, :64])
        torch.testing.assert_close(changed[:, 96:], baseline[:, 96:])
        self.assertFalse(changed[:, 64:96].any())
