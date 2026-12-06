import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

can_replay = all(
    importlib.util.find_spec(package)
    for package in ("axquant", "safetensors", "specforge", "torch")
)


@unittest.skipUnless(can_replay, "requires AX Quant and pinned SpecForge")
class TestFusionReplay(unittest.TestCase):
    def test_zero_and_trained_folds(self):
        import torch
        from stable.fusion_replay import FusionAdapter

        torch.manual_seed(5)
        base = torch.nn.Linear(11, 7, bias=False, dtype=torch.bfloat16)
        adapter = FusionAdapter(base, 2)
        x = torch.randn(8, 11, dtype=torch.bfloat16)
        original = base.weight.detach().clone()
        self.assertTrue(torch.equal(adapter.fold().weight, original))
        with torch.no_grad():
            adapter.up.normal_(std=0.04)
        updated = adapter(x)
        folded = adapter.fold()(x)
        self.assertFalse(torch.equal(base.weight, original))
        torch.testing.assert_close(folded, updated, atol=0.008, rtol=0.01)

    def test_prefill_and_only_committed_inputs_align_across_rounds(self):
        import torch
        from safetensors.torch import save_file
        from stable.fusion_replay import load_requests

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for directory in ("rounds", "prefixes"):
                (root / directory).mkdir()

            def capture_prefix(rid, seed, ids):
                save_file(
                    {
                        "ids": torch.tensor(ids),
                        "anchor": torch.tensor([7]),
                        "taps": torch.full((2, 10240), seed, dtype=torch.bfloat16),
                    },
                    root
                    / "prefixes"
                    / (hashlib.sha256(rid.encode()).hexdigest() + ".safetensors"),
                    metadata={"rid": rid},
                )

            cases, records, plan = {}, [], {}
            for split, seed in (("train", 10), ("validation", 20)):
                rid = f"axverify-{split}-000"
                prompt = [seed, seed + 1]
                plan[split] = [{"token_ids": prompt}]
                cases[rid] = hashlib.sha256(json.dumps(prompt).encode()).hexdigest()

                capture_prefix(rid, seed, prompt)
                for i, (anchor, bonus) in enumerate(((7, 9), (9, 11))):
                    save_file(
                        {
                            "accepted": torch.tensor([0]),
                            "bonus": torch.tensor([bonus]),
                            "draft": torch.arange(anchor, anchor + 8),
                            "target": torch.full((8,), bonus),
                            "pool": torch.arange(1, 17).repeat(7, 1),
                            "hidden": torch.zeros(7, 2048, dtype=torch.bfloat16),
                            "committed_taps": torch.full(
                                (1, 10240), seed + i + 1, dtype=torch.bfloat16
                            ),
                        },
                        root / "rounds" / f"{split}-{i}.safetensors",
                        metadata={"rid": rid},
                    )
                records.append(
                    {"rid": rid, "output": [7, 9, 11], "rounds": 2, "histogram": [2]}
                )
            calibration = root / "calibration.json"
            calibration.write_text(json.dumps(plan))
            (root / "provenance.json").write_text(
                json.dumps(
                    {
                        "calibration": hashlib.sha256(
                            calibration.read_bytes()
                        ).hexdigest(),
                        "cases": cases,
                    }
                )
            )
            (root / "ranked.json").write_text(json.dumps(records))
            sample = load_requests(root, calibration)["validation"][0]
            self.assertEqual(sample[1][:, 0].tolist(), [20, 20, 21, 22, 0])
            self.assertEqual(sample[2].tolist(), [2, 3])
            self.assertEqual(sample[4].sum(dim=1).tolist(), [1, 1])
            self.assertEqual(sample[6][:, 0].tolist(), [8, 10])
            capture_prefix("axverify-validation-000", 20, [77, 88])
            with self.assertRaisesRegex(ValueError, "unmatched target prefill"):
                load_requests(root, calibration)
