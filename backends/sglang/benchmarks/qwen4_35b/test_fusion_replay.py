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
    def test_prefix_objective_censors_unobserved_slots_and_stops_at_missing_gold(self):
        import torch
        from stable.distill_selector import expected_prefix_length

        reached = torch.tensor([[True, True, False], [True, True, True]])
        pool = torch.tensor([[1, 2]] * 5)
        row = {"pool": pool, "reached": reached, "gold": torch.tensor([1, 1, 1, 9, 1])}
        logits = torch.zeros(5, 2, requires_grad=True)
        value = expected_prefix_length(logits, row)
        self.assertAlmostEqual(value.item(), (0.5 + 0.25 + 0.5) / 2)
        value.backward()
        self.assertEqual(logits.grad[-1].abs().sum().item(), 0.0)

    def test_selector_teacher_odds_use_the_tail_and_rank_cutoff_for_missing_rivals(
        self,
    ):
        import torch
        from stable.distill_selector import rival_target

        ids = torch.tensor([[1, 3]] * 3)
        prob = torch.tensor([[0.55, 0.30, 0.15], [0.55, 0.30, 0.15], [0.55, 0.2, 0.25]])
        targets, known = rival_target(prob.log(), ids, torch.tensor([[3], [4], [5]]))
        self.assertEqual(known.flatten().tolist(), [True, False, False])
        self.assertTrue(
            torch.allclose(
                targets.flatten(), torch.tensor([0.55 / 0.85, 0.55 / 0.70, 0.55 / 0.75])
            )
        )

    def test_proposal_support_counts_reached_positions_and_bounds_unknown_mass(self):
        import torch
        from stable.proposal_support import support_counts

        # Only position two was rejected. Its correct token was proposed one
        # position later. The two unknown nominees can each hold at most 0.1.
        pool = torch.tensor([[[1, 2], [3, 4], [5, 6], [7, 8], [1, 2], [1, 2], [1, 2]]])
        reached = torch.tensor([[True, True, False, False, False, False, False]])
        proposed = pool[:, :, 0]
        gold = torch.tensor([[1, 5, 7, 1, 1, 1, 1]])
        ids = torch.tensor([[[5, 9]]]).expand(1, 7, 2)
        logp = torch.tensor([[[0.6, 0.1, 0.3]]]).log().expand(1, 7, 3)
        counts = support_counts(pool, reached, proposed, gold, ids, logp)
        self.assertEqual(counts["accepted"], 1)
        self.assertEqual(counts["first_rejections"], 1)
        self.assertEqual(counts["outside_all_pools"], 0)
        self.assertEqual(counts["only_in_other_pool"], 1)
        self.assertEqual(counts["in_neighbor_but_not_own"], 1)
        self.assertEqual(counts["rejected_pool_mass_lower_sum"], 0)
        self.assertAlmostEqual(counts["rejected_pool_mass_upper_sum"], 0.2)
        self.assertEqual(
            counts["first_rejections_with_target_at_least_twice_chosen"], 1
        )
        self.assertEqual(
            counts["first_rejections_with_chosen_outside_teacher_top32"], 1
        )

    def test_sibling_ceiling_counts_the_last_slot_and_clips_at_stop(self):
        import torch
        from stable.proposal_support import sibling_counts

        # One full chain, a recoverable first rejection, then a terminal
        # rejection where a correct sibling could only duplicate the bonus.
        pool = torch.tensor([1, 2]).expand(3, 7, 2)
        proposed = pool[:, :, 0]
        gold = proposed.clone()
        gold[1:, 0] = 2
        reached = torch.ones_like(proposed, dtype=torch.bool)
        reached[1:, 1:] = False
        offsets = torch.tensor([3, 11, 12])
        counts = sibling_counts(14, offsets, pool, reached, proposed, gold)
        self.assertEqual(counts["logged_commits"], 10)
        self.assertEqual(counts["lost_seventh_tokens_if_always_branch"], 1)
        self.assertEqual(counts["oracle_sibling_from_pool"], 1)
        self.assertEqual(counts["oracle_sibling_first_other_nominee"], 1)
        with self.assertRaisesRegex(ValueError, "offsets"):
            sibling_counts(
                14, offsets + torch.tensor([0, 1, 0]), pool, reached, proposed, gold
            )

    def test_branch_sampling_matches_budget_and_excludes_unavailable_rows(self):
        import torch
        from stable.fusion_replay import branch_mask

        reached = torch.tensor([[True, True, False, False]] * 4)
        eligible = torch.tensor([[True, True, True, False]] * 4)
        mask = branch_mask(reached, eligible, seed=42)
        self.assertEqual(int(mask.sum()), int(reached.sum()))
        self.assertEqual(int((mask & ~reached).sum()), 2)
        self.assertFalse((mask & ~eligible).any())
        self.assertTrue(torch.equal(mask, branch_mask(reached, eligible, seed=42)))

    def test_teacher_tail_retains_probability_and_gradient(self):
        import torch
        from stable.fusion_replay import teacher_loss

        scores = torch.zeros(1, 4, requires_grad=True)
        ids = torch.tensor([[2, 0]])
        prob = torch.tensor([[0.35, 0.20, 0.45]])
        got = teacher_loss(scores, ids, prob.log())
        expected = -(prob * torch.tensor([[0.25, 0.25, 0.5]]).log()).sum()
        torch.testing.assert_close(got, expected)
        got.backward()
        torch.testing.assert_close(
            scores.grad, torch.tensor([[0.05, 0.025, -0.1, 0.025]])
        )

    def test_only_the_target_specific_fusion_tensor_reaches_serving(self):
        import torch
        from safetensors.torch import load_file, save_file
        from stable.compare_drafters import materialize_fusion

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base, fit, target, out = (
                root / name for name in ("base", "fit", "target", "out")
            )
            for folder in (base, fit, target, out):
                folder.mkdir()

            def digest(path):
                return hashlib.sha256(path.read_bytes()).hexdigest()

            index = target / "model.safetensors.index.json"
            index.write_text("{}")
            config = base / "config.json"
            config.write_text("{}")
            original = base / "model.safetensors"
            new = fit / "fusion.safetensors"
            untouched = torch.tensor([1, 2, 3], dtype=torch.uint8)
            matrix = torch.ones(2, 4, dtype=torch.bfloat16)
            save_file({"fc.weight": matrix, "packed.weight": untouched}, original)
            save_file({"fc.weight": matrix * 3}, new)
            receipt = {
                "draft_sha256": digest(original),
                "weight_sha256": digest(new),
                "target_index_sha256": digest(index),
            }
            (fit / "result.json").write_text(json.dumps(receipt))
            materialize_fusion(base, fit, target, out)
            state = load_file(out / "model.safetensors")
            self.assertTrue(torch.equal(state["fc.weight"], matrix * 3))
            self.assertTrue(torch.equal(state["packed.weight"], untouched))
            self.assertTrue(torch.equal(load_file(original)["fc.weight"], matrix))
            self.assertTrue((out / "config.json").samefile(config))
            index.write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError, "does not belong"):
                materialize_fusion(base, fit, target, out)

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
                plan[split] = [{"token_ids": prompt, "max_new_tokens": 5}]
                cases[rid] = hashlib.sha256(json.dumps(prompt).encode()).hexdigest()

                capture_prefix(rid, seed, prompt)
                for i, (anchor, bonus) in enumerate(((7, 9), (9, 11))):
                    save_file(
                        {
                            "accepted": torch.tensor([0]),
                            "bonus": torch.tensor([bonus]),
                            "draft": torch.arange(anchor, anchor + 8),
                            "target": torch.full((8,), bonus),
                            "teacher_ids": torch.arange(bonus, bonus + 32).repeat(7, 1),
                            "teacher_logp": torch.tensor(
                                [0.5] + [0.25 / 31] * 31 + [0.25]
                            )
                            .log()
                            .repeat(7, 1),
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
            manifest = root / "provenance.json"
            manifest.write_text(
                json.dumps(dict(json.loads(manifest.read_bytes()), teacher_top_k=32))
            )
            soft = load_requests(root, calibration)["validation"][0]
            self.assertEqual(soft[9][:, 0].tolist(), [9, 11])
            self.assertEqual(soft[10].sum(dim=1).tolist(), [4, 3])
            capture_prefix("axverify-validation-000", 20, [77, 88])
            with self.assertRaisesRegex(ValueError, "unmatched target prefill"):
                load_requests(root, calibration)
