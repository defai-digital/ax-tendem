import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),
    "requires torch and safetensors",
)
class TestVerifyNorm(unittest.TestCase):
    def test_first_mismatch_and_returned_length_limit_supervision(self):
        import torch
        from safetensors.torch import save_file
        from stable.fit_verify_norm import load_positions

        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            (base / "rounds").mkdir()
            rows = []
            for i, (split, output) in enumerate(
                [("train", [7, 8, 42]), ("validation", [7, 8])]
            ):
                rid = f"axverify-{split}-000"
                tensors = {
                    "accepted": torch.tensor([1]),
                    "bonus": torch.tensor([42]),
                    "draft": torch.arange(7, 15),
                    "target": torch.tensor([8, 42, 99, 99, 99, 99, 99, 99]),
                    "pool": torch.arange(16).repeat(7, 1),
                    "hidden": torch.zeros(7, 2048, dtype=torch.bfloat16),
                }
                save_file(
                    tensors, base / "rounds" / f"{i}.safetensors", metadata={"rid": rid}
                )
                rows.append(
                    {"rid": rid, "output": output, "rounds": 1, "histogram": [0, 1]}
                )
            (base / "ranked.json").write_text(json.dumps(rows))
            (base / "provenance.json").write_text(
                json.dumps({"cases": {r["rid"]: str(i) for i, r in enumerate(rows)}})
            )
            arrays, counts = load_positions(base, device="cpu")
            self.assertEqual(arrays["train"][2].tolist(), [8, 42])
            self.assertEqual(arrays["validation"][2].tolist(), [8])
            self.assertEqual(counts["train"]["rejected_outside"], 1)
            self.assertEqual(counts["validation"]["rejected_outside"], 0)

    def test_injected_gold_only_scores_the_loss(self):
        import torch
        from stable.fit_verify_norm import report, scores

        hidden = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        pool = torch.tensor([[0, 1], [0, 1]])
        weight = torch.tensor([[2.0, 0.0], [0.0, 1.0], [4.0, 3.0]])
        gold = torch.tensor([0, 2])
        scale = torch.ones(2, requires_grad=True)
        logits, labels = scores(hidden, pool, gold, weight, scale)
        self.assertEqual(labels.tolist(), [0, 2])
        self.assertEqual(logits[:, -1].tolist(), [-torch.inf, 3.0])
        self.assertEqual(
            report((hidden, pool, gold), weight, scale)["frozen_pool_unary_hits"], 1
        )
        torch.nn.functional.cross_entropy(logits, labels).backward()
        self.assertTrue(torch.isfinite(scale.grad).all())

    def test_verified_ple_is_available_only_on_next_round_of_same_request(self):
        import torch
        from safetensors.torch import save_file
        from stable.fit_verify_norm import load_positions

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "rounds").mkdir()
            rows = []
            expected = {}
            for j, split in enumerate(("train", "validation")):
                rid = f"axverify-{split}-000"
                for i in range(2):
                    marker = 10 * j + i + 1
                    tensors = {
                        "accepted": torch.tensor([0]),
                        "bonus": torch.tensor([7]),
                        "draft": torch.arange(7, 15),
                        "target": torch.full((8,), 7),
                        "pool": torch.arange(16).repeat(7, 1),
                        "hidden": torch.zeros(7, 2048, dtype=torch.bfloat16),
                        "verified_ple": torch.full(
                            (3, 2048), marker, dtype=torch.bfloat16
                        ),
                    }
                    save_file(
                        tensors,
                        root / "rounds" / f"{j}{i}.safetensors",
                        metadata={"rid": rid},
                    )
                    if i == 0:
                        expected[(rid, 1)] = marker
                rows.append(
                    {"rid": rid, "output": [7, 7, 7], "rounds": 2, "histogram": [2]}
                )
            (root / "ranked.json").write_text(json.dumps(rows))
            (root / "provenance.json").write_text(
                json.dumps({"cases": {r["rid"]: "" for r in rows}})
            )
            features = {}
            load_positions(root, device="cpu", verified_ple=features)
            self.assertEqual(set(features), set(expected))
            for key, marker in expected.items():
                self.assertTrue((features[key] == marker).all())

    def test_ple_features_exclude_bonus_and_rejected_suffix(self):
        from stable.ple_selector import suffix_window

        self.assertEqual(suffix_window([1, 2, 3], [4, 5, 6], 0, 9), [1, 2, 3])
        self.assertEqual(suffix_window([1, 2, 3], [4, 5, 6], 1, 9), [2, 3, 4])
        self.assertEqual(suffix_window([1, 2, 3], [4, 8, 7], 1, 9), [2, 3, 4])
        self.assertEqual(suffix_window([5, 9, 3], [1], 0, 9), [9, 9, 3])

    def test_ple_shuffle_keeps_rows_outside_the_source_request(self):
        import torch
        from stable.ple_selector import permutation

        rids = ["a", "b", "c", "a", "a", "c", "d"]
        for seed in (42, 43):
            indices = permutation(rids, torch.Generator().manual_seed(seed)).tolist()
            self.assertEqual(sorted(indices), list(range(len(rids))))
            self.assertTrue(all(rids[i] != rids[j] for i, j in enumerate(indices)))
