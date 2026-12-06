import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from feature_readout import (
    FILES,
    FOLDED_PARENT,
    TARGET_HEAD,
    TARGET_INDEX,
    FeatureReadout,
    read_manifest,
    select,
)
from feature_replay import CHAT_CAPTURE, provenance, reference_rows, replay
from feature_target_alignment import projection
from safetensors.torch import save


class FeatureReadoutTests(unittest.TestCase):
    def test_target_projection_preserves_first_tie_and_global_row_indices(self):
        weights = torch.tensor([[1, 0], [1, 0], [0, 1]], dtype=torch.bfloat16)
        hidden = torch.tensor([[1, 0], [0, 1], [1, 0]])
        gold = torch.tensor([0, 2, 1])
        expected = {"mismatches": [[2, 1, 0, 0.0]], "minimum_gap": 0.0}
        for batch in (1, 2):
            self.assertEqual(projection(weights, hidden, gold, batch), expected)

    def test_abstention_threshold_token_zero_and_invalid_rows(self):
        scores = torch.tensor(
            [[4, 2.5, 0], [0, 2, 2], [0, 2, 0.501], [8, 2, -torch.inf]]
        )
        token, margin = select(scores, torch.tensor([0, 9, 3]))
        self.assertEqual(token.tolist(), [0, -1, -1, -1])
        self.assertEqual(margin[:2].tolist(), [1.5, 0])
        self.assertTrue(torch.isnan(margin[-1]))

    def test_reference_requires_reachable_tokens_and_consistent_abstentions(self):
        base = {"proposals": [0, -1], "margins": [1.5, 1.0]}
        reference_rows(base, 2, [0, 7], 1.5)
        for k, val in (
            ("proposals", [1, -1]),
            ("proposals", [0.0, -1.0]),
            ("proposals", [-1, -1]),
            ("margins", [1.5, -1]),
            ("margins", [1.5, float("nan")]),
        ):
            with self.assertRaisesRegex(ValueError, "reference"):
                reference_rows({**base, k: val}, 2, [0, 7], 1.5)

    def test_zero_threshold_returns_first_equal_maximum_in_each_batch(self):
        ids = torch.tensor([0, 22, 33, 44, 55])
        scores = torch.tensor([[1.0, 5.0, 5.0, 5.0, 4.0], [1.0, 1.0, 1.0, 1.0, 1.0]])
        tokens, gaps = select(scores, ids, 0)
        self.assertEqual(tokens.tolist(), [22, 0])
        self.assertEqual(gaps.tolist(), [0.0, 0.0])


class TrainedDeploymentTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        encoder = torch.zeros((4096, 128), dtype=torch.bfloat16)
        decoder = torch.zeros((128, 2048), dtype=torch.bfloat16)
        bias = torch.zeros((2048,), dtype=torch.bfloat16)
        basis = hashlib.sha256(
            decoder.float().numpy().astype("<f4").tobytes()
            + bias.float().numpy().astype("<f4").tobytes()
        ).hexdigest()
        self.hashes = {}
        self.put(
            "encoder_sha256",
            save({"encoder": encoder, "decoder": decoder, "bias": bias}),
        )
        self.put(
            "readout_sha256",
            save(
                {
                    "rows": torch.zeros((2, 128), dtype=torch.bfloat16),
                    "bias": torch.tensor([4.0, 2.0]),
                }
            ),
        )
        self.put("ids_sha256", b"[0, 7]")
        self.student = {
            "schema": "ax-tendem.feature-student.v1",
            "rank": 128,
            "target_index": TARGET_INDEX,
            "head_shard": TARGET_HEAD,
            "weights": {"token_fit": self.hashes["encoder_sha256"]},
        }
        self.head = {
            "schema": "ax-tendem.qwen4-folded-readout.v1",
            "parent": FOLDED_PARENT,
            "basis": basis,
            "rows": 2,
            "target_index": TARGET_INDEX,
            "target_head": TARGET_HEAD,
            "weights": self.hashes["readout_sha256"],
            "ids": self.hashes["ids_sha256"],
        }
        self.put("readout_config_sha256", json.dumps(self.head).encode())
        self.put("student_config_sha256", json.dumps(self.student).encode())

    def test_trained_replay_rejects_reference_from_another_capture(self):
        manifest = self.manifest()
        reference = provenance(manifest)
        self.assertEqual(reference["capture"], CHAT_CAPTURE)
        other = "1" * 64
        self.assertEqual(provenance(manifest, other)["capture"], other)
        with self.assertRaisesRegex(ValueError, "provenance"):
            replay(manifest, [], [], reference, "cpu", 1, other)

    def put(self, key, data):
        (self.root / FILES[key]).write_bytes(data)
        self.hashes[key] = hashlib.sha256(data).hexdigest()

    def manifest(self, **kw):
        data = json.dumps(
            {
                "schema": "ax-tendem.trained-feature.v1",
                "margin": 2.0,
                **self.hashes,
                **kw,
            }
        ).encode()
        path = self.root / (hashlib.sha256(data).hexdigest() + ".json")
        path.write_bytes(data)
        return path

    def test_legacy_mask_default_and_threshold_rounding(self):
        model = FeatureReadout(self.manifest(margin=2.00000001), "cpu")
        self.assertEqual(model.copy_mask, 234)
        h = torch.zeros(1, 2048)
        self.assertEqual(model.propose(h, h)[0].item(), 0)
        model = FeatureReadout(self.manifest(margin=2.00001, copy_mask=0), "cpu")
        self.assertEqual(model.copy_mask, 0)
        self.assertEqual(model.propose(h, h)[0].item(), -1)

    def test_bad_mask_margin_config_basis_and_modified_file(self):
        for kw in (
            {"copy_mask": None},
            {"copy_mask": False},
            {"copy_mask": 256},
            {"margin": True},
            {"margin": float("nan")},
            {"margin": 1e42},
            {"extra": 1},
        ):
            with self.assertRaises(ValueError):
                read_manifest(self.manifest(**kw))
        self.head["basis"] = "0" * 64
        self.put("readout_config_sha256", json.dumps(self.head).encode())
        with self.assertRaisesRegex(ValueError, "basis"):
            FeatureReadout(self.manifest(), "cpu")
        path = self.manifest()
        (self.root / "readout.safetensors").write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "artifact"):
            FeatureReadout(path, "cpu")
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "manifest name"):
            read_manifest(path)
